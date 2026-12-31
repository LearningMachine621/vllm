"""Compare the eval protocol with the checkout's offline GSM8K helpers."""

import ast
import hashlib
import json
import re
from pathlib import Path

from questions import (
    DIGEST,
    final_box,
    grade_math,
    groups,
    gsm_data,
    gsm_value,
    math_data,
    rows,
)


def verify_inputs():
    upstream = Path("checkout/tests/evals/gsm8k/gsm8k_eval.py")
    assert hashlib.sha256(upstream.read_bytes()).hexdigest() == "a451f28031a9d7ba30e2392a3d661bf728cf0b31c67ea5ea3e16d88b563b00f7"
    tree = ast.parse(upstream.read_text())
    helpers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("get_answer_value", "_build_gsm8k_prompts")
    ]
    assert len(helpers) == 2
    namespace = {
        "load_gsm8k_data": lambda: (rows("train"), rows("test")),
        "INVALID": -9999999,
        "ast": ast,
        "re": re,
    }
    exec(  # noqa: S102  (verified upstream test helpers only)
        compile(ast.Module(body=helpers, type_ignores=[]), str(upstream), "exec"),
        namespace,
    )
    prompts, labels = namespace["_build_gsm8k_prompts"]()
    assert list(zip(prompts, labels, strict=True)) == gsm_data()
    for text in ["", "1234", "01", "-5", "x=2.5", "x 0.7 and 2,050", "#### 30"]:
        assert gsm_value(text) == namespace["get_answer_value"](text)
    for n in (1319, 500, 256, 127, 1):
        for b in (1, 8, 16, 32):
            assigned = [list(groups(n, r, b)) for r in range(8)]
            assert len({tuple(map(len, z)) for z in assigned}) == 1
            assert sorted(
                i for rank in assigned for group in rank for i in group if i < n
            ) == list(range(n))
    assert grade_math(r"\frac{1}{2}", final_box(r"\boxed{2}\boxed{0.5}"))
    assert not grade_math("3", final_box(r"\boxed{4}"))
    assert not grade_math("3", final_box(r"\boxed{3}\boxed{"))
    assert final_box(r"<think>\boxed{5}</think>x") is None
    assert final_box(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    records = math_data()
    assert all(grade_math(ans, final_box(r"\boxed{" + ans + "}")) for _, ans in records)
    result = {
        "status": "INPUTS_ONLY_NO_MODEL",
        "data_sha256": DIGEST,
        "official_gsm8k_prompts_and_labels": len(prompts),
        "math_gold_roundtrip": len(records),
        "dp8_partition_cases": 20,
        "gsm8k_source_sha256": hashlib.sha256(upstream.read_bytes()).hexdigest(),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify_inputs()
