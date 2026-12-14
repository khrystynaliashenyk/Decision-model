"""Зведена таблиця метрик: наша модель vs zero-shot baseline, англ. тест і укр. ручний тест.

    python report.py --model out/model

Читає out/model/metrics.json (пише train.py або recalibrate.py) і, якщо є,
baseline_metrics.json, uk_metrics.json, baseline_uk.json (пише run.sh).
"""
import argparse
import json
from pathlib import Path

TYPES = ("all", "noul", "choice", "score")


def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/model")
    args = ap.parse_args()
    d = Path(args.model)

    m = load(d / "metrics.json")
    if m is None:
        raise SystemExit(f"немає {d / 'metrics.json'} - спершу запустіть train.py")
    ours = m["test_after_calibration"]

    print(f"температура T = {m['temperature']:.3f}\n")
    print(f"{'тип':8} {'n':>6} {'accuracy':>9} {'ECE до':>8} {'ECE після':>10}")
    for t in ours:
        a, b = ours[t], m["test_before_calibration"][t]
        print(f"{t:8} {a['n']:>6} {a['accuracy']:>9.3f} {b['ece']:>8.3f} {a['ece']:>10.3f}")
    print(f"\nMAE для score (у рівнях): {ours['score']['mae']:.3f}\n")

    rows = {"наша (test, англ.)": ours,
            "baseline (test, англ.)": load(d / "baseline_metrics.json"),
            "наша (укр. ручний)": load(d / "uk_metrics.json"),
            "baseline (укр. ручний)": load(d / "baseline_uk.json")}
    print(f"{'':26} " + " ".join(f"{t:>7}" for t in TYPES) + f" {'ECE all':>8}")
    for name, r in rows.items():
        if r:
            print(f"{name:26} " + " ".join(f"{r[t]['accuracy']:>7.3f}" for t in TYPES)
                  + f" {r['all']['ece']:>8.3f}")

    print(f"\nECE до калібрування {m['test_before_calibration']['all']['ece']:.3f}"
          f" -> після {ours['all']['ece']:.3f}")
    print("Згенерованих токенів на запит: 0 (модель оцінює варіанти, нічого не генерує)")


if __name__ == "__main__":
    main()
