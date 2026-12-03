#!/usr/bin/env python3
"""Run local GPU inference via Ollama's OpenAI-compatible API.

Fast alternative to PyTorch bitsandbytes on Windows/Linux consumer GPUs (e.g. RTX 4060).
Reuses the exact dataset, prompt, and JSONL schema expected by ``scripts/evaluate.py``.

Usage:
    python scripts/run_ollama.py --model qwen25-7b --workers 4
    python scripts/run_ollama.py --model qwen25-7b --questions 5 --generations 5
    python scripts/run_ollama.py --all --workers 4
"""

import argparse
import json
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI
from tqdm import tqdm

from scripts.run_hf_local import (
    build_pending_items,
    format_result_record,
    load_completed_ids,
    resolve_models,
)
from src.inference_budget.config import (
    apply_benchmark_config,
    configure_isolated_caches,
    get_generation_params,
    load_config,
    load_env,
    resolve_path,
)
from src.inference_budget.dataset import load_processed_dataset
from src.inference_budget.prompting import load_prompt_template


def resolve_ollama_tag(entry: Dict[str, Any]) -> str:
    """Return the Ollama model tag for a config entry or direct tag input."""
    return entry.get("ollama_tag") or entry["repo_id"]


def run_single_request(
    client: OpenAI,
    ollama_tag: str,
    custom_id: str,
    prompt: str,
    gen_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute one chat completion request against Ollama and format the JSONL record."""
    resp = client.chat.completions.create(
        model=ollama_tag,
        messages=[{"role": "user", "content": prompt}],
        temperature=float(gen_params.get("temperature", 0.7)),
        top_p=float(gen_params.get("top_p", 1.0)),
        max_tokens=int(gen_params.get("max_tokens", 1024)),
    )
    choice = resp.choices[0]
    usage = resp.usage
    return format_result_record(
        custom_id=custom_id,
        model_id=ollama_tag,
        content=choice.message.content or "",
        finish_reason=choice.finish_reason or "stop",
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
    )


def verify_ollama_gpu(
    ollama_tag: str,
    base_url: str,
    min_vram_ratio: float = 0.99,
) -> float:
    """Warm-load the model in Ollama and assert it resides on GPU VRAM (no CPU offload)."""
    base_root = re.sub(r"/v1/?$", "", base_url.rstrip("/"))
    load_req = urllib.request.Request(
        f"{base_root}/api/generate",
        data=json.dumps({"model": ollama_tag, "keep_alive": "10m"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(load_req, timeout=120) as resp:
        resp.read()

    with urllib.request.urlopen(f"{base_root}/api/ps", timeout=30) as resp:
        ps_data = json.loads(resp.read().decode("utf-8"))

    target_base = ollama_tag.split(":", 1)[0]
    matched = None
    for m in ps_data.get("models", []):
        name = m.get("name", "") or m.get("model", "")
        if name in (ollama_tag, f"{ollama_tag}:latest") or name.split(":", 1)[0] == target_base:
            matched = m
            break

    if not matched:
        raise RuntimeError(
            f"GPU check failed: '{ollama_tag}' did not appear in Ollama /api/ps after loading."
        )

    size = int(matched.get("size", 0) or 0)
    size_vram = int(matched.get("size_vram", 0) or 0)
    vram_ratio = (size_vram / size) if size > 0 else 0.0
    if size_vram <= 0 or vram_ratio < min_vram_ratio:
        raise RuntimeError(
            f"GPU required (--require-gpu): '{ollama_tag}' loaded at {vram_ratio*100:.1f}% GPU "
            f"(size_vram={size_vram}, size={size}). "
            "Check CUDA/nvidia-smi, set OLLAMA_NUM_GPU=999, OLLAMA_CONTEXT_LENGTH=3072, "
            "OLLAMA_FLASH_ATTENTION=1, OLLAMA_KV_CACHE_TYPE=q8_0, or reduce --workers."
        )

    print(f"Verified '{ollama_tag}' on GPU: {vram_ratio*100:.1f}% VRAM ({size_vram / 1e9:.2f} GB).")
    return vram_ratio


def run_ollama_model(
    ollama_tag: str,
    pending: List[Tuple[str, str]],
    output_path: Path,
    gen_params: Dict[str, Any],
    base_url: str,
    workers: int,
    require_gpu: bool = False,
) -> None:
    """Run all pending requests concurrently against a local Ollama server."""
    client = OpenAI(base_url=base_url, api_key="ollama")

    # Verify model is available in Ollama before launching worker pool
    available = {m.id for m in client.models.list().data}
    if ollama_tag not in available and f"{ollama_tag}:latest" not in available:
        raise RuntimeError(
            f"Model '{ollama_tag}' not found in Ollama at {base_url}. "
            f"Run: ollama pull {ollama_tag}"
        )

    if require_gpu:
        verify_ollama_gpu(ollama_tag, base_url)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    failures = 0

    with open(output_path, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(run_single_request, client, ollama_tag, cid, prompt, gen_params): cid
                for cid, prompt in pending
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc=ollama_tag):
                cid = futures[fut]
                try:
                    record = fut.result()
                except Exception as exc:
                    failures += 1
                    record = {"custom_id": cid, "response": None, "error": str(exc)}
                with write_lock:
                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()

    if failures:
        print(f"WARNING: {failures} request(s) failed for {ollama_tag}. Re-run to retry.")


def main():
    parser = argparse.ArgumentParser(
        description="Run models via local Ollama OpenAI-compatible server."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name from config.yaml (e.g. qwen25-7b) or an Ollama tag (e.g. qwen2.5:7b).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all models listed in config/config.yaml sequentially.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:11434/v1",
        help="Ollama OpenAI-compatible base URL (default: http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent requests (match OLLAMA_NUM_PARALLEL; default: 4).",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=None,
        help="Optional subset of first Q questions (e.g. for a quick smoke test).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Optional generations per question override.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="gsm8k",
        help="Benchmark key from config.yaml (default: gsm8k; e.g. math500).",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Abort immediately unless Ollama loads 100%% of model weights onto GPU VRAM.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional custom output JSONL path (only valid for single-model runs).",
    )
    args = parser.parse_args()

    configure_isolated_caches()
    load_env()
    config = apply_benchmark_config(load_config(), args.benchmark)
    models = resolve_models(config, args.model, args.all)

    if args.output and len(models) > 1:
        print("ERROR: --output cannot be used with --all.")
        sys.exit(1)

    dataset = load_processed_dataset(config)
    if args.questions is not None:
        dataset = dataset.head(args.questions)
    n_generations = args.generations or config["experiment"]["generations_per_question"]
    template = load_prompt_template(config)
    gen_params = get_generation_params(config)
    raw_dir = resolve_path(config["paths"]["results_raw"]).parent
    bench_prefix = config["experiment"]["benchmark"]

    for entry in models:
        name = entry["name"]
        ollama_tag = resolve_ollama_tag(entry)
        output_path = Path(args.output) if args.output else raw_dir / f"{name}_results.jsonl"

        completed_ids = load_completed_ids(output_path)
        pending = build_pending_items(
            dataset, template, n_generations, completed_ids, prefix=bench_prefix
        )

        print("=" * 60)
        print(f"Model:      {name} (ollama: {ollama_tag})")
        print(f"Workers:    {args.workers} | Base URL: {args.base_url}")
        print(f"Completed:  {len(completed_ids)} | Remaining: {len(pending)}")
        print(f"Output:     {output_path}")

        if not pending:
            print("All requests already completed. Skipping.")
            continue

        run_ollama_model(
            ollama_tag=ollama_tag,
            pending=pending,
            output_path=output_path,
            gen_params=gen_params,
            base_url=args.base_url,
            workers=args.workers,
            require_gpu=args.require_gpu,
        )
        print(f"Finished {name} -> {output_path}")


if __name__ == "__main__":
    main()

