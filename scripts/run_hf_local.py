#!/usr/bin/env python3
"""Run local/cloud GPU inference directly using Hugging Face models.

Resumable batch-style runner designed for Google Colab / Kaggle / GPU nodes
(or multi-model comparisons without Sheshnag). Writes completions in the
exact JSONL format expected by ``scripts/evaluate.py``.

Usage:
    python scripts/run_hf_local.py --model qwen25-7b
    python scripts/run_hf_local.py --all --batch-size 8 --quantization 4bit
    python scripts/run_hf_local.py --model qwen25-7b --questions 5 --generations 5
"""

import argparse
import gc
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference_budget.config import (
    apply_benchmark_config,
    configure_isolated_caches,
    get_generation_params,
    load_config,
    load_env,
    resolve_path,
)
from src.inference_budget.dataset import load_processed_dataset
from src.inference_budget.prompting import format_prompt, load_prompt_template


def _slugify(repo_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "-", repo_id.split("/")[-1]).strip("-").lower()


def resolve_models(config: Dict[str, Any], model_arg: Optional[str], run_all: bool) -> List[Dict[str, str]]:
    """Resolve requested model(s) from config['models'] or a direct HF repo ID."""
    configured = config.get("models", [])
    if run_all:
        if not configured:
            raise ValueError("No models defined under 'models' in config/config.yaml")
        return configured

    if not model_arg:
        raise ValueError("Specify --model <name-or-hf-repo-id> or --all")

    for entry in configured:
        if model_arg in (entry.get("name"), entry.get("repo_id")):
            return [entry]

    return [{"name": _slugify(model_arg), "repo_id": model_arg, "family": model_arg, "params": ""}]


def load_completed_ids(output_path: Path) -> Set[str]:
    """Read already-written custom_ids so interrupted runs can resume cleanly."""
    completed: Set[str] = set()
    if not output_path.exists():
        return completed
    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("custom_id")
                if cid and rec.get("error") is None and rec.get("response") is not None:
                    completed.add(cid)
            except json.JSONDecodeError:
                continue
    return completed


def build_pending_items(
    dataset,
    template: str,
    n_generations: int,
    completed_ids: Set[str],
    prefix: str = "gsm8k",
) -> List[Tuple[str, str]]:
    """Build ordered (custom_id, prompt_text) pairs skipping completed IDs."""
    pending: List[Tuple[str, str]] = []
    for _, row in dataset.iterrows():
        q_id = int(row["question_id"])
        prompt = format_prompt(template, row["question"])
        for g_id in range(1, n_generations + 1):
            custom_id = f"{prefix}_q{q_id:06d}_g{g_id:04d}"
            if custom_id not in completed_ids:
                pending.append((custom_id, prompt))
    return pending


def format_result_record(
    custom_id: str,
    model_id: str,
    content: str,
    finish_reason: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> Dict[str, Any]:
    """Format one completion in the JSONL schema expected by evaluation.py."""
    return {
        "custom_id": custom_id,
        "response": {
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "total_tokens": int(prompt_tokens + completion_tokens),
            },
        },
        "error": None,
    }


def _apply_chat_prompt(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def run_transformers_backend(
    repo_id: str,
    pending: List[Tuple[str, str]],
    output_path: Path,
    gen_params: Dict[str, Any],
    batch_size: int,
    quantization: str,
    trust_remote_code: bool = False,
    require_gpu: bool = False,
) -> None:
    """Run batched generation with Hugging Face transformers (+ optional 4-bit bitsandbytes)."""
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required (--require-gpu), but torch.cuda.is_available() is False.")

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id, token=token, trust_remote_code=trust_remote_code
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {
        "device_map": {"": 0} if require_gpu else "auto",
        "token": token,
        "trust_remote_code": trust_remote_code,
    }
    if quantization == "4bit":
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(repo_id, **model_kwargs)
    model.eval()

    temperature = float(gen_params.get("temperature", 0.7))
    top_p = float(gen_params.get("top_p", 1.0))
    max_new_tokens = int(gen_params.get("max_tokens", 1024))
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as out_f:
        for start in tqdm(range(0, len(pending), batch_size), desc=repo_id):
            chunk = pending[start : start + batch_size]
            cids = [item[0] for item in chunk]
            formatted_prompts = [_apply_chat_prompt(tokenizer, item[1]) for item in chunk]

            inputs = tokenizer(formatted_prompts, return_tensors="pt", padding=True)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            input_padded_len = inputs["input_ids"].shape[1]

            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else 1.0,
                    top_p=top_p,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )

            for row_idx, cid in enumerate(cids):
                prompt_tokens = int(inputs["attention_mask"][row_idx].sum().item())
                gen_ids = generated[row_idx, input_padded_len:]
                # Trim trailing pad tokens while preserving generated text
                non_pad = (gen_ids != pad_id).nonzero(as_tuple=True)[0]
                if len(non_pad) > 0:
                    last_idx = int(non_pad[-1].item()) + 1
                    trimmed_ids = gen_ids[:last_idx]
                else:
                    trimmed_ids = gen_ids[:0]

                completion_tokens = int(len(trimmed_ids))
                hit_limit = completion_tokens >= max_new_tokens and (
                    completion_tokens == 0 or int(trimmed_ids[-1].item()) != eos_id
                )
                finish_reason = "length" if hit_limit else "stop"
                text = tokenizer.decode(trimmed_ids, skip_special_tokens=True)

                record = format_result_record(
                    custom_id=cid,
                    model_id=repo_id,
                    content=text,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                out_f.write(json.dumps(record) + "\n")
            out_f.flush()

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_vllm_backend(
    repo_id: str,
    pending: List[Tuple[str, str]],
    output_path: Path,
    gen_params: Dict[str, Any],
    batch_size: int,
    quantization: str,
    trust_remote_code: bool = False,
    require_gpu: bool = False,
) -> None:
    """Run high-throughput batched generation using vLLM."""
    if require_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required (--require-gpu), but torch.cuda.is_available() is False.")
    from vllm import LLM, SamplingParams

    llm_kwargs: Dict[str, Any] = {
        "model": repo_id,
        "dtype": "float16",
        "trust_remote_code": trust_remote_code,
    }
    if quantization == "4bit":
        llm_kwargs["quantization"] = "bitsandbytes"
        llm_kwargs["load_format"] = "bitsandbytes"

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=float(gen_params.get("temperature", 0.7)),
        top_p=float(gen_params.get("top_p", 1.0)),
        max_tokens=int(gen_params.get("max_tokens", 1024)),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as out_f:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            cids = [item[0] for item in chunk]
            formatted_prompts = [_apply_chat_prompt(tokenizer, item[1]) for item in chunk]
            outputs = llm.generate(formatted_prompts, sampling)

            for cid, out in zip(cids, outputs):
                cand = out.outputs[0]
                record = format_result_record(
                    custom_id=cid,
                    model_id=repo_id,
                    content=cand.text,
                    finish_reason=cand.finish_reason or "stop",
                    prompt_tokens=len(out.prompt_token_ids),
                    completion_tokens=len(cand.token_ids),
                )
                out_f.write(json.dumps(record) + "\n")
            out_f.flush()
            print(f"[{repo_id}] Progress: {min(start + batch_size, len(pending))}/{len(pending)}")

    del llm
    gc.collect()


def main():
    parser = argparse.ArgumentParser(
        description="Run Hugging Face models directly and save evaluation-ready JSONL."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name from config.yaml (e.g. qwen25-7b) or Hugging Face repo ID.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all models listed in config/config.yaml sequentially.",
    )
    parser.add_argument(
        "--backend",
        choices=["transformers", "vllm"],
        default="transformers",
        help="Inference backend (default: transformers).",
    )
    parser.add_argument(
        "--quantization",
        choices=["4bit", "none"],
        default="4bit",
        help="Weight precision (default: 4bit for 16GB GPUs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Prompts per inference batch (default: 8).",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=None,
        help="Optional subset of first Q questions (e.g. for a quick pilot).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="Optional generations per question override.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional custom output JSONL path (only valid for single-model runs).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="gsm8k",
        help="Benchmark key from config.yaml (default: gsm8k; e.g. math500).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom modeling code from Hugging Face repositories.",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail fast if CUDA is unavailable and force all model weights onto GPU (no CPU offload).",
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
        repo_id = entry["repo_id"]
        output_path = Path(args.output) if args.output else raw_dir / f"{name}_results.jsonl"

        completed_ids = load_completed_ids(output_path)
        pending = build_pending_items(
            dataset, template, n_generations, completed_ids, prefix=bench_prefix
        )

        print("=" * 60)
        print(f"Model:      {name} ({repo_id})")
        print(f"Backend:    {args.backend} | Quantization: {args.quantization}")
        print(f"Completed:  {len(completed_ids)} | Remaining: {len(pending)}")
        print(f"Output:     {output_path}")

        if not pending:
            print("All requests already completed. Skipping.")
            continue

        trust_remote_code = bool(entry.get("trust_remote_code", False)) or args.trust_remote_code
        if args.backend == "vllm":
            run_vllm_backend(
                repo_id, pending, output_path, gen_params, args.batch_size,
                args.quantization, trust_remote_code=trust_remote_code,
                require_gpu=args.require_gpu,
            )
        else:
            run_transformers_backend(
                repo_id, pending, output_path, gen_params, args.batch_size,
                args.quantization, trust_remote_code=trust_remote_code,
                require_gpu=args.require_gpu,
            )

        print(f"Finished {name} -> {output_path}")


if __name__ == "__main__":
    main()

