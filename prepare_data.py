"""Збирає тренувальні дані з готових датасетів HuggingFace в один формат.

    python prepare_data.py --out data --per_source 20000

Формат рядка jsonl:
    {"state": "...", "type": "noul|choice|score", "instructions": "...",
     "criteria": {...} | [...] | null, "label": "yes"/"no" | ключ варіанта | номер рівня}

Джерела:
    noul   - BoolQ; MNLI ("чи випливає з тексту, що ...")
    choice - MNLI (3 варіанти), AG News, DBpedia-14 (випадкові підмножини класів)
    score  - Yelp (5 або 3 рівні задоволеності)
Інструкції та описи варіантів англійською.
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

rnd = random.Random(0)


def take(ds, n):
    """Перемішує і бере n прикладів (або всі, якщо в датасеті менше)."""
    ds = ds.shuffle(seed=0)
    return ds.select(range(min(n, len(ds))))


# ------------------------------------------------------------------ noul

def boolq(split, n):
    ds = take(load_dataset("google/boolq", split=split), n)
    for r in ds:
        q = r["question"].strip().capitalize() + "?"
        yield {"state": r["passage"], "type": "noul", "instructions": q,
               "criteria": None, "label": "yes" if r["answer"] else "no"}


def mnli(split, n):
    ds = take(load_dataset("nyu-mll/multi_nli", split=split), n)
    for r in ds:
        if r["label"] not in (0, 1, 2):
            continue
        h = r["hypothesis"]
        if rnd.random() < 0.5 and r["label"] != 1:  # так/ні: entailment vs contradiction
            yield {"state": r["premise"], "type": "noul",
                   "instructions": f"Does the text imply that \"{h}\"?",
                   "criteria": None, "label": "yes" if r["label"] == 0 else "no"}
        else:
            crit = {"entailment": "The statement follows from the text",
                    "neutral": "The text neither confirms nor refutes it",
                    "contradiction": "The statement contradicts the text"}
            yield {"state": r["premise"], "type": "choice",
                   "instructions": f"How does the statement \"{h}\" relate to the text?",
                   "criteria": crit, "label": ["entailment", "neutral", "contradiction"][r["label"]]}


# ------------------------------------------------------------------ choice

AG = {"world": "World news and politics",
      "sports": "Sports",
      "business": "Business and economy",
      "scitech": "Science and technology"}

DBP = ["Company", "Educational institution", "Artist", "Athlete", "Office holder / politician",
       "Means of transportation", "Building", "Natural place", "Village or town", "Animal",
       "Plant", "Music album", "Film", "Book or written work"]
DBP_KEYS = ["company", "school", "artist", "athlete", "politician", "transport", "building",
            "nature", "village", "animal", "plant", "album", "film", "book"]


def subset_choice(state, gold, keys, descs, instructions):
    """Випадкова підмножина класів (2..6), що містить правильний."""
    others = [k for k in keys if k != gold]
    chosen = [gold] + rnd.sample(others, rnd.randint(1, min(5, len(others))))
    rnd.shuffle(chosen)
    crit = {k: descs[k] for k in chosen}
    if rnd.random() < 0.3:  # іноді додаємо "інше", а правильний клас прибираємо
        if len(chosen) > 2 and rnd.random() < 0.5:
            del crit[gold]
            gold = "other"
        crit["other"] = "Anything else"
    return {"state": state, "type": "choice", "instructions": instructions,
            "criteria": crit, "label": gold}


def ag_news(split, n):
    ds = take(load_dataset("fancyzhx/ag_news", split=split), n)
    keys = list(AG)
    for r in ds:
        descs = dict(AG)
        yield subset_choice(r["text"], keys[r["label"]], keys, descs,
                            "What is this text about?")


def dbpedia(split, n):
    ds = take(load_dataset("fancyzhx/dbpedia_14", split=split), n)
    descs = dict(zip(DBP_KEYS, DBP))
    for r in ds:
        yield subset_choice(f'{r["title"]}. {r["content"]}', DBP_KEYS[r["label"]], DBP_KEYS, descs,
                            "What kind of entity is this article about?")


# ------------------------------------------------------------------ score

YELP5 = ["Very dissatisfied", "Somewhat dissatisfied", "Neutral", "Somewhat satisfied", "Very satisfied"]
YELP3 = ["Dissatisfied", "Neutral / mixed", "Satisfied"]


def yelp(split, n):
    ds = take(load_dataset("Yelp/yelp_review_full", split=split), n)
    for r in ds:
        # 3 рівні, як у прикладі із завдання (frustration). 5 рівнів Yelp розрізнити
        # важко навіть людям (сусідні 4 і 5 зірок), тому точність там низька.
        crit, label = YELP3, [0, 0, 1, 2, 2][r["label"]]
        yield {"state": r["text"][:2000], "type": "score",
               "instructions": "How satisfied is the author?",
               "criteria": crit, "label": label}


# ------------------------------------------------------------------ main

SOURCES = {  # назва: (функція, train split, eval split)
    "boolq": (boolq, "train", "validation"),
    "mnli": (mnli, "train", "validation_matched"),
    "ag_news": (ag_news, "train", "test"),
    "dbpedia": (dbpedia, "train", "test"),
    "yelp": (yelp, "train", "test"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--per_source", type=int, default=20000, help="тренувальних прикладів з джерела")
    ap.add_argument("--eval_per_source", type=int, default=1000, help="для val і для test окремо")
    ap.add_argument("--sources", default=",".join(SOURCES))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = [], [], []
    for name in args.sources.split(","):
        fn, tr_split, ev_split = SOURCES[name]
        print("завантажую", name)
        train += list(fn(tr_split, args.per_source))
        ev = list(fn(ev_split, 2 * args.eval_per_source))
        val += ev[:len(ev) // 2]
        test += ev[len(ev) // 2:]

    for rows, fname in ((train, "train"), (val, "val"), (test, "test")):
        rnd.shuffle(rows)
        with open(out / f"{fname}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(fname, len(rows))


if __name__ == "__main__":
    main()
