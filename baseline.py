"""Zero-shot baseline: готова NLI-модель без донавчання на тих самих тестових даних."""
import json
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import build_options, label_index
from evaluate import compute_metrics

name, data, out = sys.argv[1], sys.argv[2], sys.argv[3]
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
entail = {k.lower(): v for k, v in model.config.label2id.items()}["entailment"]

logits, labels, types = [], [], []
with torch.no_grad(), open(data, encoding="utf-8") as f:
    for line in f:
        ex = json.loads(line)
        options = build_options(ex)
        hyps = [f'{ex["instructions"]} Answer: {text}' for _, text in options]
        enc = tok([ex["state"]] * len(hyps), hyps, truncation="only_first", max_length=512,
                  padding=True, return_tensors="pt").to(device)
        # наскільки ймовірно, що кожен варіант "випливає з тексту"
        logits.append(model(**enc).logits.float().log_softmax(-1)[:, entail].cpu())
        labels.append(label_index(ex, options))
        types.append(ex["type"])

res, _, _ = compute_metrics(logits, torch.tensor(labels), types)
with open(out, "w") as f:
    json.dump(res, f, indent=2)
