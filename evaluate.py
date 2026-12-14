"""Метрики: accuracy, ECE (калібрування), NLL; підбір температури; reliability diagram.

Запуск окремо:  python evaluate.py --model out/model --data data/test.jsonl
"""
import argparse
import json
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import DecisionModel, collate, load_tokenizer, to_model_inputs


@torch.no_grad()
def collect_logits(model, loader, device):
    """Логіти кожного прикладу (лише справжні варіанти), мітки й типи."""
    model.eval()
    logits, labels, types = [], [], []
    for batch in loader:
        if batch is None:
            continue
        out = model(**to_model_inputs(batch, device)).cpu()
        for i in range(out.shape[0]):
            logits.append(out[i][batch["opt_valid"][i]])
        labels += batch["labels"].tolist()
        types += batch["types"]
    return logits, torch.tensor(labels), types


def pad_logits(logits):
    K = max(len(x) for x in logits)
    out = torch.full((len(logits), K), -1e4)
    for i, x in enumerate(logits):
        out[i, :len(x)] = x
    return out


def fit_temperature(logits, labels):
    """Temperature scaling: одна скалярна T, мінімізуємо NLL на валідації."""
    z = pad_logits(logits)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return log_t.exp().item()


def ece_score(conf, correct, n_bins=15):
    """Expected Calibration Error: зважена різниця між впевненістю і точністю по кошиках."""
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = torch.zeros(())
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean() * (conf[m].mean() - correct[m].float().mean()).abs()
    return float(ece)


def compute_metrics(logits, labels, types, temperature=1.0):
    z = pad_logits(logits) / temperature
    probs = z.softmax(-1)
    conf, pred = probs.max(-1)
    correct = pred == labels
    res = {"all": {"n": len(labels), "accuracy": float(correct.float().mean()),
                   "ece": ece_score(conf, correct),
                   "nll": float(F.cross_entropy(z, labels))}}
    by_type = defaultdict(list)
    for i, t in enumerate(types):
        by_type[t].append(i)
    for t, idx in by_type.items():
        idx = torch.tensor(idx)
        res[t] = {"n": len(idx), "accuracy": float(correct[idx].float().mean()),
                  "ece": ece_score(conf[idx], correct[idx])}
    if "score" in res:  # MAE: на скільки рівнів у середньому помиляється очікуване значення
        idx = by_type["score"]
        levels = torch.arange(probs.shape[1], dtype=probs.dtype)
        expected = (probs[idx] * levels).sum(-1)
        res["score"]["mae"] = float((expected - labels[idx]).abs().mean())
    return res, conf, correct


def reliability_plot(conf, correct, path, title="", n_bins=10):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = torch.linspace(0, 1, n_bins + 1)
    xs, accs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(float(conf[m].mean()))
            accs.append(float(correct[m].float().mean()))
            counts.append(int(m.sum()))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="ідеальне калібрування")
    ax.plot(xs, accs, "o-", label="модель")
    ax.set_xlabel("впевненість моделі")
    ax.set_ylabel("частка правильних відповідей")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    from train import JsonlDataset

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max_len", type=int, help="за замовчуванням той, з яким тренували")
    ap.add_argument("--plot", default="reliability.png")
    ap.add_argument("--json_out", help="зберегти метрики після калібрування в цей json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(args.model)
    model = DecisionModel.load(args.model, device)
    ds = JsonlDataset(args.data, tok, args.max_len or model.max_len, shuffle_options=False)
    loader = DataLoader(ds, batch_size=args.bs, collate_fn=lambda b: collate(b, tok.pad_token_id))
    logits, labels, types = collect_logits(model, loader, device)

    raw, _, _ = compute_metrics(logits, labels, types, 1.0)
    cal, conf, correct = compute_metrics(logits, labels, types, model.temperature)
    print(json.dumps({"before_calibration": raw,
                      f"after_calibration (T={model.temperature:.3f})": cal},
                     indent=2, ensure_ascii=False))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2, ensure_ascii=False)
    reliability_plot(conf, correct, args.plot, f"T={model.temperature:.2f}")
    print("графік калібрування:", args.plot)


if __name__ == "__main__":
    main()
