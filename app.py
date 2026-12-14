"""Streamlit-демо моделі рішень: живі передбачення натренованої моделі.

    streamlit run app.py

Ваги завантажуються з Hugging Face (REPO нижче).
"""
import json
from pathlib import Path

import streamlit as st
from huggingface_hub import snapshot_download

from common import Predictor

REPO = "YuliiaSalishchceva/decision-model"
ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Модель рішень", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Завантажую модель (перший раз кілька хвилин)...")
def get_predictor():
    return Predictor(snapshot_download(REPO), device="cpu")


# ---------------------------------------------------------------- стан форми

def questions_from_request(req):
    out = []
    for name, q in req["questions"].items():
        crit = q.get("criteria")
        if q["type"] == "choice":
            text = "\n".join(f"{k}: {v}" for k, v in crit.items())
        elif q["type"] == "score":
            text = "\n".join(crit)
        else:
            text = ""
        out.append({"name": name, "type": q["type"], "instructions": q.get("instructions", ""),
                    "criteria": text})
    return out


if "questions" not in st.session_state:
    example = json.loads((ROOT / "example_request.json").read_text(encoding="utf-8"))
    st.session_state.state = example["state"]
    st.session_state.questions = questions_from_request(example)


def build_questions(rows):
    """Рядки форми -> словник questions у форматі /v1/systemone (або ValueError)."""
    questions = {}
    for i, r in enumerate(rows, 1):
        name = r["name"].strip() or f"q{i}"
        if name in questions:
            raise ValueError(f"назва «{name}» повторюється")
        if not r["instructions"].strip():
            raise ValueError(f"«{name}»: введіть запитання")
        q = {"type": r["type"], "instructions": r["instructions"].strip()}
        lines = [x.strip() for x in r["criteria"].splitlines() if x.strip()]
        if r["type"] == "choice":
            crit = {}
            for line in lines:
                key, sep, desc = line.partition(":")
                crit[key.strip()] = desc.strip() if sep else key.strip()
            if len(crit) < 2:
                raise ValueError(f"«{name}»: потрібно щонайменше 2 варіанти")
            q["criteria"] = crit
        elif r["type"] == "score":
            if len(lines) < 2:
                raise ValueError(f"«{name}»: потрібно щонайменше 2 рівні")
            q["criteria"] = lines
        questions[name] = q
    if not questions:
        raise ValueError("додайте хоча б одне запитання")
    return questions


# ---------------------------------------------------------------- інтерфейс

st.title("🧭 Модель рішень")
st.caption("Encoder-only модель на mmBERT-base: читає текст і відповідає на запитання трьох типів — "
           "так/ні, вибір варіанта і оцінка за шкалою. Нічого не генерує, тому формат відповіді завжди правильний.")

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Текст")
    st.session_state.state = st.text_area("Текст", st.session_state.state, height=140,
                                          label_visibility="collapsed")

    st.subheader("Запитання")
    types = {"noul": "так / ні", "choice": "вибір", "score": "шкала"}
    for i, q in enumerate(st.session_state.questions):
        with st.container(border=True):
            c1, c2, c3 = st.columns([3, 2, 1])
            q["name"] = c1.text_input("Назва", q["name"], key=f"name{i}")
            q["type"] = c2.selectbox("Тип", list(types), index=list(types).index(q["type"]),
                                     format_func=types.get, key=f"type{i}")
            if c3.button("✕", key=f"del{i}", help="видалити запитання"):
                st.session_state.questions.pop(i)
                st.rerun()
            q["instructions"] = st.text_input("Запитання", q["instructions"], key=f"instr{i}")
            if q["type"] == "choice":
                q["criteria"] = st.text_area("Варіанти — по одному в рядку, «ключ: опис»",
                                             q["criteria"], key=f"crit{i}", height=110)
            elif q["type"] == "score":
                q["criteria"] = st.text_area("Рівні — по одному в рядку, від найменшого",
                                             q["criteria"], key=f"crit{i}", height=90)
    if st.button("＋ Додати запитання"):
        st.session_state.questions.append({"name": f"q{len(st.session_state.questions) + 1}",
                                           "type": "noul", "instructions": "", "criteria": ""})
        st.rerun()

with right:
    st.subheader("Відповідь")
    if st.button("Відповісти", type="primary", width="stretch"):
        try:
            if not st.session_state.state.strip():
                raise ValueError("введіть текст")
            questions = build_questions(st.session_state.questions)
            answers, usage = get_predictor().predict(st.session_state.state, questions)
            st.session_state.result = (questions, answers, usage)
        except ValueError as e:
            st.error(str(e))

    if "result" in st.session_state:
        questions, answers, usage = st.session_state.result
        for name, a in answers.items():
            with st.container(border=True):
                st.markdown(f"**{name}** — {questions[name]['instructions']}")
                if a["type"] == "noul":
                    p = a["noul"]
                    st.metric("відповідь", "так" if p >= 0.5 else "ні", f"P(так) = {p:.0%}",
                              delta_color="off")
                    st.progress(p)
                elif a["type"] == "choice":
                    st.metric("вибір", a["choice"], f"впевненість {a['confidence']:.0%}",
                              delta_color="off")
                    for k, p in a["probabilities"].items():
                        st.progress(p, text=f"{k} — {p:.0%}")
                else:
                    best = max(a["probabilities"], key=a["probabilities"].get)
                    st.metric("оцінка", f"{a['score']:.2f}", a["legend"][best], delta_color="off")
                    for k, p in a["probabilities"].items():
                        st.progress(p, text=f"{k}. {a['legend'][k]} — {p:.0%}")
        st.caption(f"вхідних токенів: {usage['input_tokens']}, згенерованих: {usage['output_tokens']}")
        with st.expander("JSON (формат /v1/systemone)"):
            st.json({"answers": answers, "usage": usage})
