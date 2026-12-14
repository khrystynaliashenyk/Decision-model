"""API у форматі /v1/systemone.

    MODEL_DIR=out/model uvicorn server:app --port 8000

    curl -X POST localhost:8000/v1/systemone -H 'Content-Type: application/json' -d @example_request.json
"""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from common import Predictor

MODEL_NAME = os.environ.get("MODEL_NAME", "decision-0.1.0")
app = FastAPI(title="Decision model")
predictor = Predictor(os.environ.get("MODEL_DIR", "out/model"))


class Request(BaseModel):
    model: str = "latest"
    state: str
    questions: dict[str, dict]


def validate(questions):
    for name, q in questions.items():
        t = q.get("type")
        if t not in ("noul", "choice", "score"):
            raise HTTPException(400, f"{name}: type має бути noul, choice або score")
        if t == "choice" and (not isinstance(q.get("criteria"), dict) or len(q["criteria"]) < 2):
            raise HTTPException(400, f"{name}: для choice criteria - словник з >= 2 варіантів")
        if t == "score" and (not isinstance(q.get("criteria"), list) or len(q["criteria"]) < 2):
            raise HTTPException(400, f"{name}: для score criteria - список з >= 2 рівнів")


@app.post("/v1/systemone")
def systemone(req: Request):
    if not req.questions:
        raise HTTPException(400, "questions порожній")
    validate(req.questions)
    try:
        answers, usage = predictor.predict(req.state, req.questions)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"model": MODEL_NAME, "answers": answers, "usage": usage}
