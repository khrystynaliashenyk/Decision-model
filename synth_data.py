"""Синтетичні українські дані: абзаци з української Вікіпедії + запитання від LLM.

Потрібен будь-який OpenAI-сумісний API:
    export OPENAI_API_KEY=...
    export OPENAI_BASE_URL=...   # необов'язково (OpenRouter, локальна модель тощо)
    python synth_data.py --n 3000 --model gpt-4o-mini --out data/synth_uk.jsonl

Результат у тому ж форматі, що й prepare_data.py; можна дописати до train.jsonl:
    cat data/synth_uk.jsonl >> data/train.jsonl
(частину краще залишити для val/test, щоб перевірити якість на українській)
"""
import argparse
import json
import random

from datasets import load_dataset
from openai import OpenAI

PROMPT = """Ось фрагмент тексту:
---
{text}
---
Склади запитання до цього тексту українською. Поверни ЛИШЕ JSON такого вигляду:
{{
  "noul": [
    {{"instructions": "запитання так/ні, відповідь на яке ТАК", "label": "yes"}},
    {{"instructions": "запитання так/ні, відповідь на яке НІ (правдоподібне, але хибне)", "label": "no"}}
  ],
  "choice": {{
    "instructions": "запитання з вибором",
    "criteria": {{"коротка_назва_1": "опис варіанта", "коротка_назва_2": "...", "коротка_назва_3": "..."}},
    "label": "коротка_назва правильного варіанта"
  }},
  "score": {{
    "instructions": "запитання про ступінь чогось у тексті (наприклад, наскільки текст технічний / емоційний / позитивний)",
    "criteria": ["опис рівня 0 (найменше)", "опис рівня 1", "опис рівня 2"],
    "label": 0
  }}
}}
Вимоги: відповіді мають однозначно випливати з тексту; варіанти choice - правдоподібні;
ключі criteria - латиницею, без пробілів; label у score - ціле число від 0 до 2."""


def paragraphs(min_len=300, max_len=1500):
    ds = load_dataset("wikimedia/wikipedia", "20231101.uk", split="train", streaming=True)
    for art in ds.shuffle(seed=0, buffer_size=10_000):
        paras = [p for p in art["text"].split("\n") if min_len <= len(p) <= max_len]
        if paras:
            yield random.choice(paras)


def to_rows(text, js):
    rows = []
    for q in js.get("noul", []):
        if q.get("label") in ("yes", "no"):
            rows.append({"state": text, "type": "noul", "instructions": q["instructions"],
                         "criteria": None, "label": q["label"]})
    c = js.get("choice")
    if c and c.get("label") in c.get("criteria", {}):
        rows.append({"state": text, "type": "choice", **{k: c[k] for k in ("instructions", "criteria", "label")}})
    s = js.get("score")
    if s and isinstance(s.get("label"), int) and 0 <= s["label"] < len(s.get("criteria", [])):
        rows.append({"state": text, "type": "score", **{k: s[k] for k in ("instructions", "criteria", "label")}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="скільки абзаців обробити")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--out", default="data/synth_uk.jsonl")
    args = ap.parse_args()

    client = OpenAI()
    done = 0
    with open(args.out, "a", encoding="utf-8") as f:
        for text in paragraphs():
            if done >= args.n:
                break
            try:
                resp = client.chat.completions.create(
                    model=args.model, temperature=0.7,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": PROMPT.format(text=text)}])
                rows = to_rows(text, json.loads(resp.choices[0].message.content))
            except Exception as e:  # поганий JSON, ліміти API тощо - просто пропускаємо
                print("пропуск:", e)
                continue
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0:
                print(f"{done}/{args.n}")


if __name__ == "__main__":
    main()
