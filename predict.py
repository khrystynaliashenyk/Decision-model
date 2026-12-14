"""Передбачення без сервера: запит у форматі /v1/systemone з json-файлу.

    python predict.py --model out/model --request example_request.json
"""
import argparse
import json

from common import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="out/model")
    ap.add_argument("--request", default="example_request.json")
    args = ap.parse_args()

    req = json.load(open(args.request, encoding="utf-8"))
    answers, usage = Predictor(args.model).predict(req["state"], req["questions"])
    print(json.dumps({"answers": answers, "usage": usage}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
