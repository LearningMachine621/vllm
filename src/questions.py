"""Pinned evaluation examples and scorers for the v2 audit."""

import ast
import hashlib
import json
import re
from pathlib import Path

DIGEST = {
    "train": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "math500": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
}
SIZE = {"train": 7473, "test": 1319, "math500": 500}
GSM_STOP = ["Question", "Assistant:", "<|separator|>"]
MATH_SUFFIX = r"Please reason step by step and put only the final answer in \boxed{}."


def rows(key, root=Path("inputs")):
    raw = (root / f"{key}.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST[key]:
        raise ValueError(f"Unexpected dataset {key}")
    data = [
        json.loads(line)
        for line in raw.splitlines()
        if line and not line.startswith(b"#")
    ]
    assert len(data) == SIZE[key]
    return data


def gsm_value(text):
    # Match tests/evals/gsm8k/gsm8k_eval.py at 06d3f129.
    numbers = re.findall(r"\d+", text.replace(",", ""))
    if not numbers:
        return -9999999
    try:
        return ast.literal_eval(numbers[-1])
    except SyntaxError:
        return -9999999


def gsm_data():
    train = rows("train")
    prefix = "".join(
        f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in train[:5]
    )
    data = [
        (prefix + f"Question: {s['question']}\nAnswer:", gsm_value(s["answer"]))
        for s in rows("test")
    ]
    assert all(x != -9999999 for _, x in data)
    return data


def math_data():
    return [(s["problem"] + "\n" + MATH_SUFFIX, s["answer"]) for s in rows("math500")]


def groups(count, rank, batch=16, world=8):
    assert count > 0 and 0 <= rank < world and batch > 0
    for first in range(0, count, batch * world):
        n = min(batch, (count - first + world - 1) // world)
        yield [first + rank + j * world for j in range(n)]


def final_box(text):
    # Reject a partial final answer instead of substituting an earlier box.
    text = text.rsplit("</think>", 1)[-1]
    pos = text.rfind(r"\boxed{")
    if pos < 0:
        return None
    start = pos + len(r"\boxed{")
    depth = 1
    for j in range(start, len(text)):
        if text[j - 1] == "\\":
            continue
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
        if depth == 0:
            return text[start:j].strip() or None
    return None


def grade_math(gold, pred):
    """Verify the final boxed expression only. Never execute generated code."""
    if not pred or len(pred) > 2048:
        return False
    if gold.strip() == pred.strip():
        return True
    from math_verify import LatexExtractionConfig, parse, verify

    def latex(x):
        return parse(
            "$" + x.strip("$") + "$",
            extraction_config=[LatexExtractionConfig()],
            fallback_mode="no_fallback",
            parsing_timeout=3,
        )

    g, p = latex(gold), latex(pred)
    return bool(g and p and verify(g, p, timeout_seconds=3))
