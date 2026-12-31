"""Verify the patch and reaggregate the evidence offline with NumPy."""

import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from measurements import summary
from ra_analyze import report

if not __debug__:
    raise SystemExit("Enable Python assertions")


def verify(actual, expected, path=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            verify(actual[key], expected[key], path + "/" + key)
    elif isinstance(expected, (tuple, list)):
        for a, b in zip(actual, expected, strict=True):
            verify(a, b, path)
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-11), (
            path,
            actual,
            expected,
        )
    else:
        assert actual == expected, path


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    for line in Path("SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    p = read("evidence/revision.json")
    assert p["base"] == "cf7709fcc01a39eb5b86f65361e297f150f8557b"
    assert hashlib.sha256(Path("route-a.patch").read_bytes()).hexdigest() == p["patch"]
    root = Path("data")
    assert read(root / "gates.json")["fp8_used"] == {
        "callback": False,
        "wo_a_needs_bf16": False,
        "wo_b_needs_bf16": False,
        "gemm_rs_bound": False,
        "eligible": True,
    }
    verify(summary(root), read("evidence/projections.json"))
    print("Layer checks, GPU medians, dispatch and graph checks passed")
    scores = report(root, ["base", "port"], archived=True, archive_dir=Path("evidence"))
    verify(scores, read("evidence/route_a.json"))
    print(
        "Verified weights, 8 ranks per arm, 262144 positions, 1319 GSM8K and 500 MATH-500 grades, all paired estimates"
    )
    if Path("evidence/http.json").is_file():
        sys.path.insert(0, str(Path("http").resolve()))
        from compare import compare

        from repeats import compute

        verify(compute(root), read("evidence/repeats.json"))

        verify(
            compare(root / "httpbase", root / "httpport"), read("evidence/http.json")
        )
        print("Verified loopback streaming results")
    print("PASS", p["patch"])


if __name__ == "__main__":
    main()
