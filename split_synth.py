"""Ділить синтетичні українські дані: 20% у data/test_uk.jsonl, решту дописує в data/train.jsonl.

    python split_synth.py data/synth_uk.jsonl
"""
import random
import sys

rows = open(sys.argv[1], encoding="utf-8").readlines()
random.Random(0).shuffle(rows)
k = len(rows) // 5
open("data/test_uk.jsonl", "w", encoding="utf-8").writelines(rows[:k])
open("data/train.jsonl", "a", encoding="utf-8").writelines(rows[k:])
print("український тест:", k, "| додано в train:", len(rows) - k)
