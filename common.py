"""Спільне ядро: формат прикладів, токенізація з розмітою варіантів, модель.

Ідея (підхід 4, encoder-only):
    [CLS] текст [SEP] запитання [SEP] <|choice|> варіант 1 <|choice|> варіант 2 ... [SEP]
Енкодер читає все разом. Для кожного варіанта беремо середнє векторів його токенів,
лінійна голова дає логіт, softmax по варіантах -> ймовірності.
Так/ні (noul) = вибір із двох варіантів "yes"/"no"; score = вибір серед рівнів.
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

OPT_TOKEN = "<|choice|>"
NOUL_OPTIONS = [("yes", "yes"), ("no", "no")]
MAX_OPTION_TOKENS = 48  # скільки токенів максимум на опис одного варіанта


# ---------------------------------------------------------------- формат

def build_options(ex):
    """Приклад -> список (ключ, текст варіанта)."""
    t = ex["type"]
    if t == "noul":
        return list(NOUL_OPTIONS)
    if t == "choice":
        return [(str(k), f"{k}: {v}") for k, v in ex["criteria"].items()]
    if t == "score":
        return [(str(i), f"{i}: {v}") for i, v in enumerate(ex["criteria"])]
    raise ValueError(f"невідомий тип запитання: {t}")


def label_index(ex, options):
    lab = ex["label"]
    if ex["type"] == "noul":
        lab = "yes" if lab in (1, True, "yes", "так") else "no"
    return [k for k, _ in options].index(str(lab))


# ---------------------------------------------------------------- токенізація

def load_tokenizer(name_or_path):
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if OPT_TOKEN not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [OPT_TOKEN]})
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.sep_token
    return tok


def encode(tok, state, qtype, instructions, options, max_len=512):
    """Повертає (input_ids, spans), де spans[i] = (початок, кінець) токенів i-го варіанта."""
    opt_id = tok.convert_tokens_to_ids(OPT_TOKEN)
    q_ids = tok(f"[{qtype}] {instructions}", add_special_tokens=False)["input_ids"]
    opt_ids = [[opt_id] + tok(text, add_special_tokens=False)["input_ids"][:MAX_OPTION_TOKENS]
               for _, text in options]
    start = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
    sep = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
    start, sep = [start] if start is not None else [], [sep] if sep is not None else []

    budget = max_len - len(start) - 3 * len(sep) - len(q_ids) - sum(map(len, opt_ids))
    if budget < 8:
        raise ValueError("запитання і варіанти не вміщуються в max_len")
    s_ids = tok(state, add_special_tokens=False)["input_ids"][:budget]  # обрізаємо лише текст

    ids = start + s_ids + sep + q_ids + sep
    spans = []
    for o in opt_ids:
        spans.append((len(ids), len(ids) + len(o)))
        ids = ids + o
    return ids + sep, spans


def collate(items, pad_id):
    """items: список dict(ids, spans[, label, type]); None-и пропускаються."""
    items = [x for x in items if x is not None]
    if not items:  # жоден приклад батча не вмістився в max_len
        return None
    B = len(items)
    L = max(len(x["ids"]) for x in items)
    K = max(len(x["spans"]) for x in items)
    input_ids = torch.full((B, L), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, L), dtype=torch.long)
    opt_mask = torch.zeros((B, K, L))
    opt_valid = torch.zeros((B, K), dtype=torch.bool)
    for b, x in enumerate(items):
        n = len(x["ids"])
        input_ids[b, :n] = torch.tensor(x["ids"])
        attention_mask[b, :n] = 1
        for k, (s, e) in enumerate(x["spans"]):
            opt_mask[b, k, s:e] = 1.0
            opt_valid[b, k] = True
    batch = dict(input_ids=input_ids, attention_mask=attention_mask,
                 opt_mask=opt_mask, opt_valid=opt_valid)
    if "label" in items[0]:
        batch["labels"] = torch.tensor([x["label"] for x in items])
        batch["types"] = [x["type"] for x in items]
    return batch


MODEL_KEYS = ("input_ids", "attention_mask", "opt_mask", "opt_valid")


def to_model_inputs(batch, device):
    return {k: batch[k].to(device) for k in MODEL_KEYS}


# ---------------------------------------------------------------- модель

class DecisionModel(nn.Module):
    def __init__(self, name_or_path):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name_or_path)
        h = self.encoder.config.hidden_size
        # "логістична регресія" над усередненим вектором варіанта
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(h, 1))
        self.temperature = 1.0  # підбирається після тренування (temperature scaling)
        self.max_len = 512      # зберігається разом з моделлю: однаковий при тренуванні й інференсі

    def forward(self, input_ids, attention_mask, opt_mask, opt_valid):
        H = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = opt_mask.to(H.dtype)
        pooled = torch.einsum("bkl,bld->bkd", m, H) / m.sum(-1, keepdim=True).clamp(min=1)
        logits = self.head(pooled).squeeze(-1).float()
        return logits.masked_fill(~opt_valid, -1e4)

    def save(self, out_dir, tok):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out)
        tok.save_pretrained(out)
        torch.save(self.head.state_dict(), out / "head.pt")
        (out / "decision_config.json").write_text(json.dumps({"temperature": self.temperature, "max_len": self.max_len}))

    @classmethod
    def load(cls, path, device="cpu"):
        path = Path(path)
        m = cls(path)
        m.head.load_state_dict(torch.load(path / "head.pt", map_location="cpu"))
        cfg = path / "decision_config.json"
        if cfg.exists():
            data = json.loads(cfg.read_text())
            m.temperature = data["temperature"]
            m.max_len = data.get("max_len", 512)
        return m.to(device).eval()


# ---------------------------------------------------------------- інференс (формат /v1/systemone)

class Predictor:
    def __init__(self, path, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = load_tokenizer(path)
        self.model = DecisionModel.load(path, self.device)
        self.max_len = self.model.max_len

    @torch.no_grad()
    def predict(self, state, questions):
        names, metas, items = [], [], []
        for name, q in questions.items():
            options = build_options(q)
            ids, spans = encode(self.tok, state, q["type"], q.get("instructions", ""),
                                options, self.max_len)
            names.append(name)
            metas.append((q, options))
            items.append({"ids": ids, "spans": spans})

        batch = collate(items, self.tok.pad_token_id)
        logits = self.model(**to_model_inputs(batch, self.device))
        probs = torch.softmax(logits / self.model.temperature, -1).cpu()

        answers = {}
        for i, (name, (q, options)) in enumerate(zip(names, metas)):
            p = {k: round(probs[i, j].item(), 4) for j, (k, _) in enumerate(options)}
            if q["type"] == "noul":
                answers[name] = {"type": "noul", "noul": p["yes"]}
            elif q["type"] == "choice":
                ranked = dict(sorted(p.items(), key=lambda kv: -kv[1]))
                best = next(iter(ranked))
                answers[name] = {"type": "choice", "choice": best,
                                 "probabilities": ranked, "confidence": ranked[best]}
            else:  # score: очікуване значення рівня
                score = sum(int(k) * v for k, v in p.items())
                answers[name] = {"type": "score", "score": round(score, 2),
                                 "confidence": max(p.values()), "probabilities": p,
                                 "legend": {str(j): c for j, c in enumerate(q["criteria"])}}
        usage = {"input_tokens": int(batch["attention_mask"].sum()), "output_tokens": 0}
        return answers, usage
