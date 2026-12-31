"""Tokenize a pinned public WikiText-2 raw test split without remote code."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

text = Path("inputs/wiki.txt")
assert hashlib.sha256(text.read_bytes()).hexdigest() == (
    "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"
)
tokenizer = Tokenizer.from_file("/model/tokenizer.json")
tokens = tokenizer.encode(text.read_text(), add_special_tokens=False).ids
n = min(256, (len(tokens) - 1) // 1024)
assert n >= 128
out = Path("inputs.jsonl")
with out.open("w") as f:
    for i in range(n):
        print(json.dumps({"ids": tokens[1024 * i : 1024 * i + 1025]}), file=f)
print(n, n * 1024, len(tokens), hashlib.sha256(out.read_bytes()).hexdigest())
