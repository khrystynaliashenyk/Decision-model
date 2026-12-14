import json, sys, torch
from torch.utils.data import DataLoader
from common import DecisionModel, collate, load_tokenizer
from evaluate import collect_logits, compute_metrics, fit_temperature, reliability_plot
from train import JsonlDataset

out, max_len = sys.argv[1], int(sys.argv[2])
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = load_tokenizer(out)
model = DecisionModel.load(out, device)
model.max_len = max_len

def logits_for(path):
    dl = DataLoader(JsonlDataset(path, tok, max_len, False), batch_size=32,
                    collate_fn=lambda b: collate(b, tok.pad_token_id))
    return collect_logits(model, dl, device)

lg, y, _ = logits_for("data/val.jsonl")
T = fit_temperature(lg, y)
lg, y, types = logits_for("data/test.jsonl")
before, _, _ = compute_metrics(lg, y, types, 1.0)
after, conf, correct = compute_metrics(lg, y, types, T)
json.dump({"temperature": T, "max_len": max_len}, open(f"{out}/decision_config.json", "w"))
json.dump({"test_before_calibration": before, "test_after_calibration": after, "temperature": T},
          open(f"{out}/metrics.json", "w"), indent=2, ensure_ascii=False)
reliability_plot(conf, correct, f"{out}/reliability.png", f"test, T={T:.2f}")
print(f"T={T:.3f} | ECE: {before['all']['ece']:.3f} -> {after['all']['ece']:.3f}")
