"""Load each model with a real answer prompt and report whether it fits on the GPU.

Uses Ollama's own numbers: /api/ps gives the model's total size and the part in GPU memory (size_vram);
anything less than 100% means layers spilled to the CPU, which is much slower. Also reports the
generation speed and the time per answer.

    python hpc/fit_check.py qwen2.5-7b-16k qwen2.5-14b-16k --ctx 16384 4096

Reads OLLAMA_HOST (set by hpc/ollama_env.sh). Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

HOST = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
PROMPTS = Path(__file__).resolve().parent.parent / "flat_rag_baseline" / "results"


def call(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def sample_prompt() -> str:
    """The longest prompt from a dry run if one exists, else a stand-in of similar length (~10 turns)."""
    files = sorted(PROMPTS.glob("prompts_*.jsonl"))
    prompts = [json.loads(l)["prompt"] for f in files for l in f.read_text(encoding="utf-8").splitlines() if l]
    if prompts:
        return max(prompts, key=len)
    turn = '1:56 pm on 8 May, 2023: Caroline said, "I went to a LGBTQ support group yesterday and it was so powerful."\n'
    return turn * 12 + "\nQuestion: When did Caroline go to the LGBTQ support group? Short answer:"


def check(model: str, ctx: int, prompt: str) -> dict:
    t0 = time.time()
    r = call("/api/generate", {"model": model, "prompt": prompt, "stream": False, "keep_alive": "5m",
                               "options": {"num_ctx": ctx, "temperature": 0, "num_predict": 60}})
    wall = time.time() - t0
    loaded = next((m for m in call("/api/ps").get("models", []) if m["name"].startswith(model)), {})
    size, vram = loaded.get("size", 0), loaded.get("size_vram", 0)
    # second call: model already loaded, so this is the per-answer time an evaluation run will see
    t1 = time.time()
    r2 = call("/api/generate", {"model": model, "prompt": prompt, "stream": False, "keep_alive": "5m",
                                "options": {"num_ctx": ctx, "temperature": 0, "num_predict": 60}})
    per_answer = time.time() - t1
    call("/api/generate", {"model": model, "keep_alive": 0})  # unload before the next test
    return {"model": model, "num_ctx": ctx, "size_gb": round(size / 1e9, 2), "in_gpu_gb": round(vram / 1e9, 2),
            "gpu_share": f"{100 * vram / size:.0f}%" if size else "?",
            "tokens_per_s": round(r2["eval_count"] / (r2["eval_duration"] / 1e9), 1) if r2.get("eval_duration") else None,
            "first_load_s": round(wall, 1), "per_answer_s": round(per_answer, 2), "answer": r["response"][:60]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--ctx", nargs="+", type=int, default=[16384])
    a = ap.parse_args()

    prompt = sample_prompt()
    print(f"prompt: {len(prompt)} characters (~{len(prompt) // 4} tokens)\n")
    rows = []
    for m in a.models:
        for c in a.ctx:
            try:
                rows.append(check(m, c, prompt))
            except Exception as e:  # out of memory, missing model
                rows.append({"model": m, "num_ctx": c, "error": str(e)[:120]})
            print(json.dumps(rows[-1]), flush=True)
    print("\nmodel | num_ctx | size GB | in GPU GB | GPU share | tok/s | s/answer")
    for r in rows:
        print(" | ".join(str(r.get(k, "-")) for k in
                         ("model", "num_ctx", "size_gb", "in_gpu_gb", "gpu_share", "tokens_per_s", "per_answer_s")))
    print("\nfits = GPU share 100%. Below that, part of the model runs on the CPU and every answer is slower.")
