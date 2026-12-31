"""Supplementary GSM8K repetitions after the timed server runs."""

import asyncio
import hashlib
import json
import os
from pathlib import Path

import aiohttp

from questions import GSM_STOP, gsm_data, gsm_value


async def test(root, url, prompts, rep):
    limit = asyncio.Semaphore(192)
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=192),
        timeout=aiohttp.ClientTimeout(total=240),
    ) as client:

        async def q(i, item):
            prompt, gold = item
            async with (
                limit,
                client.post(
                    url + "/v1/completions",
                    json={
                        "model": "/model",
                        "prompt": prompt,
                        "temperature": 0,
                        "seed": 42,
                        "max_tokens": 256,
                        "stop": GSM_STOP,
                        "stream": False,
                    },
                    headers={"X-data-parallel-rank": str(i % 8)},
                ) as response,
            ):
                if response.status != 200:
                    raise ValueError("GSM8K request failed", response.status)
                result = await response.json()
            choice = result["choices"][0]
            text = choice["text"]
            pred = gsm_value(text)
            return {
                "i": i,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "input_n": result["usage"]["prompt_tokens"],
                "n": result["usage"]["completion_tokens"],
                "at_limit": choice["finish_reason"] == "length",
                "parsed": pred != -9999999,
                "correct": pred == gold,
            }

        rows = await asyncio.gather(*(q(i, item) for i, item in enumerate(prompts)))
        assert [x["i"] for x in rows] == list(range(1319))
        print(
            "RA_HTTP_GSM", rep, sum(x["correct"] for x in rows), len(rows), flush=True
        )
        (root / f"gsm{rep}.json").write_text(json.dumps(rows))


def repeat_gsm(root, url):
    prompts = gsm_data()
    for r in range(3):
        asyncio.run(test(root, url, prompts, r))


if __name__ == "__main__":
    repeat_gsm(Path(os.environ["RA_HTTP_DIR"]), "http://127.0.0.1:18381")
