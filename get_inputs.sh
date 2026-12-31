#!/usr/bin/env bash
# Fetch the public benchmark files into a private, untracked input directory.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p inputs
for split in train test; do
  curl -fLsS --retry 2 "https://vllm-public-assets.s3.us-west-2.amazonaws.com/ci-datasets/gsm8k/$split.jsonl" -o "inputs/$split.jsonl"
done
curl -fLsS --retry 2 'https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl' -o inputs/math500.jsonl
curl -fLsS --retry 2 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet' -o inputs/wiki.parquet
uv run --no-project --with duckdb==2.0.1 python - <<'PY'
from pathlib import Path
import hashlib
import duckdb
def check(file, expected):
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == expected, file
check('inputs/wiki.parquet','5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91')
rows=duckdb.execute("SELECT text FROM read_parquet('inputs/wiki.parquet')").fetchall()
Path('inputs/wiki.txt').write_text("".join(text for text, in rows))
check('inputs/wiki.txt','bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a')
check('inputs/train.jsonl','17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465')
check('inputs/test.jsonl','3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14')
check('inputs/math500.jsonl','35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132')
PY
"${PY:?Set PY to an interpreter with tokenizers}" -B src/corpus.py
echo '9dfcb7d83b7de5b06a7887e05064b5d6888fe3484a6dc6e08db0b4ac29a76e15  inputs.jsonl' | sha256sum -c -
