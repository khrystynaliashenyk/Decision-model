"""Тренування моделі рішень.

    python train.py --model jhu-clsp/mmBERT-base \
        --train data/train.jsonl --val data/val.jsonl --test data/test.jsonl --out out/model

Після тренування: підбирає температуру на val, рахує метрики на test,
зберігає модель, metrics.json і reliability.png у --out.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import get_linear_schedule_with_warmup

from common import (DecisionModel, build_options, collate, encode, label_index,
                    load_tokenizer, to_model_inputs)
from evaluate import collect_logits, compute_metrics, fit_temperature, reliability_plot


class JsonlDataset(Dataset):
    def __init__(self, path, tok, max_len, shuffle_options=True, limit=None):
        with open(path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if limit:
            self.rows = self.rows[:limit]
        self.tok, self.max_len, self.shuffle = tok, max_len, shuffle_options

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        ex = self.rows[i]
        options = build_options(ex)
        # перемішуємо варіанти, щоб модель не вчила "правильна відповідь зазвичай перша"
        if self.shuffle and ex["type"] == "choice":
            random.shuffle(options)
        try:
            ids, spans = encode(self.tok, ex["state"], ex["type"], ex.get("instructions", ""),
                                options, self.max_len)
        except ValueError:
            return None
        return {"ids": ids, "spans": spans, "label": label_index(ex, options), "type": ex["type"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="jhu-clsp/mmBERT-base",
                    help="базовий енкодер; для англійської можна answerdotai/ModernBERT-base")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--test")
    ap.add_argument("--out", default="out/model")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--limit", type=int, help="взяти лише N прикладів (для швидкої перевірки)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=2, help="зупинитись після N епох без покращення на val")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)

    tok = load_tokenizer(args.model)
    model = DecisionModel(args.model)
    model.encoder.resize_token_embeddings(len(tok))  # додали токен <|choice|>
    model.max_len = args.max_len
    model.to(device)

    pad = tok.pad_token_id
    mk = lambda path, shuffle: JsonlDataset(path, tok, args.max_len, shuffle, args.limit)
    train_dl = DataLoader(mk(args.train, True), batch_size=args.bs, shuffle=True,
                          collate_fn=lambda b: collate(b, pad), num_workers=2)
    val_dl = DataLoader(mk(args.val, False), batch_size=args.bs * 2,
                        collate_fn=lambda b: collate(b, pad))

    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.head_lr},
    ], weight_decay=0.01)
    steps = math.ceil(len(train_dl) / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    use_cuda = device == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=use_cuda and amp_dtype == torch.float16)

    best_acc, bad_epochs = -1.0, 0
    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        for step, batch in enumerate(train_dl):
            # остання група в епосі може бути коротшою за grad_accum
            group = min(args.grad_accum, len(train_dl) - (step - step % args.grad_accum))
            if batch is not None:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    logits = model(**to_model_inputs(batch, device))
                loss = F.cross_entropy(logits, batch["labels"].to(device)) / group
                scaler.scale(loss).backward()
                if step % 100 == 0:
                    print(f"epoch {epoch} step {step}/{len(train_dl)} loss {loss.item() * group:.4f}")
            if (step + 1) % args.grad_accum == 0 or step + 1 == len(train_dl):
                if any(p.grad is not None for p in model.parameters()):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()

        logits, labels, types = collect_logits(model, val_dl, device)
        m, _, _ = compute_metrics(logits, labels, types)
        print(f"epoch {epoch} ({(time.time() - t0) / 60:.1f} хв) val:", json.dumps(m, ensure_ascii=False))
        if m["all"]["accuracy"] > best_acc:
            best_acc, bad_epochs = m["all"]["accuracy"], 0
            model.save(out, tok)
            print(f"  збережено найкращу модель (val accuracy {best_acc:.3f})")
        else:
            bad_epochs += 1
            print(f"  без покращення ({bad_epochs}/{args.patience})")
            if bad_epochs >= args.patience:
                print("  рання зупинка")
                break

    # ---- калібрування на val
    model = DecisionModel.load(out, device)
    logits, labels, types = collect_logits(model, val_dl, device)
    model.temperature = fit_temperature(logits, labels)
    model.save(out, tok)
    print(f"температура: {model.temperature:.3f}")

    # ---- фінальна оцінка на test
    if args.test:
        test_dl = DataLoader(mk(args.test, False), batch_size=args.bs * 2,
                             collate_fn=lambda b: collate(b, pad))
        logits, labels, types = collect_logits(model, test_dl, device)
        before, _, _ = compute_metrics(logits, labels, types, 1.0)
        after, conf, correct = compute_metrics(logits, labels, types, model.temperature)
        metrics = {"test_before_calibration": before, "test_after_calibration": after,
                   "temperature": model.temperature}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        reliability_plot(conf, correct, out / "reliability.png", f"test, T={model.temperature:.2f}")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
