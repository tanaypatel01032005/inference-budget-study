# Inference Budget Study

> **Does letting an AI solve a math problem multiple times and taking a majority vote actually help—and when should you stop?**

A reproducible study across **36,000 completions**, **5 open-weight models**, and **2 math benchmarks (`GSM8K` + `MATH-500`)** measuring accuracy vs. token cost across generation budgets $N \in \{1, 3, 5, 10, 20\}$.

**Quick Jump:** [Overview](#overview) · [Real-World Benefits](#why-it-matters-real-world-benefits) · [MATH-500 Results](#math-500-competition-math--4-models) · [GSM8K Results](#gsm8k-grade-school-math--5-models) · [How It Works](#how-the-system-is-implemented) · [Run It Yourself](#quick-start)

---

## Overview

When an AI answers a multi-step math question once ($N=1$), a single slip ruins the answer. Instead, we can generate **$N$ independent answers** (`temperature = 0.7`) and take the **majority vote** (*self-consistency*). The trade-off is cost: $20$ tries use **$20\times$ more tokens and time**.

To measure that trade-off cleanly:
- Every model sees the exact same **200 questions** per benchmark (`seed=42`) and the same prompt.
- Instead of trusting a single lucky shuffle, results are **averaged over 200 orderings** per question (with exact expectations at $N=1$).
- Real prompt + completion **token costs** and **paired statistical tests** (`10,000` bootstrap & permutation checks) verify which gains are real vs. noise.

### Main Findings

1. **Smaller models can beat bigger ones with voting (`MATH-500`):** At $N=1$, `qwen25-7b` (`7.6B`) beats `phi4-mini` (`3.8B`) (`53.2%` vs. `48.3%`). By $N=10$–$20$, `phi4-mini` gains **+14.0%** and **overtakes `qwen25-7b`** (`62.3%` vs. `61.6%`) while using **19% fewer tokens** (`phi4-mini` at $N=10$ beats `qwen25-7b` at $N=20$ using **2.5× fewer tokens**).
2. **Easy math maxes out early (`GSM8K`):** Strong models (`>90%` at $N=1$) saturate by **$N=3$–$10$**. On harder `MATH-500` problems, models like `llama31-8b` (**+16.2%**) keep improving all the way through $N=20$.
3. **Difficulty sweet spot:** Voting works best on medium-hard problems (`MATH` Levels 2–3: **+19% to +26%**) and helps less on Olympiad-level `Level 5` problems (**+3% to +10%**) where single-try accuracy is under 30%.

---

## Why It Matters (Real-World Benefits)

- **Cut LLM API & GPU Costs:** Know when to stop sampling—stopping at $N=5$–$10$ instead of running $N=20$ everywhere saves **50%–75% compute** with virtually identical accuracy.
- **Run Smaller Models on Cheaper Hardware:** A quantized `3.8B` model (`phi4-mini`, ~2.5 GB VRAM) with voting matches or beats `7B–9B` models on standard 8 GB laptops and edge GPUs.
- **Route Compute by Question Difficulty:** Use $N=1$–$3$ for routine arithmetic, $N=10$ for tricky multi-step derivations, and verifiers/tools instead of brute-force resampling on frontier problems.
- **More Reliable Math & QA Tools:** Turns brittle single-pass generation (`86.8%` on `llama31-8b`) into steady consensus (**`95.5%`**) for tutoring, grading, and quantitative reasoning apps.

---

## MATH-500 (Competition Math — 4 Models)

*200 level-stratified problems (Levels 1–5) × 20 generations × 4 models = 16,000 completions (`max_tokens: 2048`). (`gemma2-9b` omitted on MATH-500.)*

| Model | Size | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Total Gain | Tokens / Q ($N=20$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `phi4-mini` | 3.8B | 48.28% | 53.65% | 58.21% | **61.79%** | **62.30%** | **+14.03 pp** ($p=0.0001$) | **12,173** |
| `qwen25-7b` | 7.6B | **53.20%** | **56.28%** | **58.67%** | 60.56% | 61.64% | +8.44 pp ($p=0.0001$) | 15,054 |
| `llama31-8b` | 8.0B | 38.70% | 43.83% | 48.13% | 52.85% | 54.94% | **+16.24 pp** ($p=0.0001$) | 15,834 |
| `mistral-7b` | 7.2B | 9.70% | 10.87% | 12.94% | 15.55% | 17.59% | +7.89 pp ($p=0.0001$) | 13,003 |

![MATH-500 Accuracy Scaling Curve](results/math500/analysis/figures/multi_model_comparison.png)

![MATH-500 Accuracy vs Token Cost](results/math500/analysis/figures/multi_model_accuracy_vs_tokens.png)

<details>
<summary><b>More MATH-500 charts & difficulty breakdown (Level 1–5)</b></summary>

![MATH-500 Marginal Accuracy Gains](results/math500/analysis/figures/multi_model_marginal_gain.png)

| Difficulty Tier | `phi4-mini` ($1 \to 20$) | `qwen25-7b` ($1 \to 20$) | `llama31-8b` ($1 \to 20$) | `mistral-7b` ($1 \to 20$) |
|---|---:|---:|---:|---:|
| Level 1 ($n=17$) | 77.4% → 82.4% (`+5.0`) | 72.4% → 76.5% (`+4.1`) | 76.2% → 88.2% (`+12.1`) | 27.4% → 44.3% (`+16.9`) |
| Level 2 ($n=36$) | 78.1% → **97.2%** (`+19.2`) | 74.6% → 79.3% (`+4.7`) | 70.4% → 86.1% (`+15.7`) | 22.6% → 37.0% (`+14.4`) |
| Level 3 ($n=42$) | 63.8% → 83.3% (`+19.5`) | 69.8% → 83.3% (`+13.6`) | 43.3% → 69.0% (**`+25.7`**) | 7.1% → 18.1% (`+11.0`) |
| Level 4 ($n=51$) | 35.3% → 49.1% (`+13.8`) | 43.3% → 53.8% (`+10.5`) | 27.5% → 44.1% (`+16.7`) | 4.5% → 7.1% (`+2.5`) |
| Level 5 ($n=54$) | 19.4% → 28.8% (`+9.4`) | 29.4% → 35.7% (`+6.4`) | 12.8% → 22.9% (`+10.1`) | 2.4% → 5.8% (`+3.3`) |

*Note: On `llama31-8b`, 423 of 4,000 completions (`10.6%`) hit the 2,048-token cap (`finish_reason="length"`). Full paired stats: [reports/math500_results_summary.md](reports/math500_results_summary.md).*

</details>

---

## GSM8K (Grade-School Math — 5 Models)

*200 grade-school word problems × 20 generations × 5 models = 20,000 completions (`max_tokens: 1024`).*

| Model | Size | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Total Gain | Tokens / Q ($N=20$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25-7b` | 7.6B | **93.72%** | **95.25%** | **95.82%** | **96.18%** | **96.26%** | +2.53 pp ($p=0.0001$) | 8,515 |
| `phi4-mini` | 3.8B | 91.38% | 94.14% | 95.29% | 95.87% | 95.50% | +4.12 pp ($p=0.0001$) | 6,507 |
| `llama31-8b` | 8.0B | 86.75% | 91.09% | 93.21% | 94.71% | 95.50% | +8.75 pp ($p=0.0001$) | 6,899 |
| `gemma2-9b` | 9.2B | 92.37% | 93.20% | 93.48% | 93.46% | 93.50% | +1.13 pp ($p=0.0522$) | **5,751** |
| `mistral-7b` | 7.2B | 51.22% | 58.75% | 66.67% | 73.34% | **77.20%** | **+25.97 pp** ($p=0.0001$) | 7,824 |

**Key GSM8K Observations:**
- **`qwen25-7b` leads across every budget (`93.72% → 96.26%`),** correcting an earlier single-shuffle (`seed=42`) estimate where `phi4-mini` appeared ahead at $N=1$.
- **Early saturation for strong models:** `gemma2-9b` levels off right after **$N=3$**, while `qwen25-7b`, `phi4-mini`, and `llama31-8b` plateau after **$N=10$** ($10 \to 20$ $p \ge 0.115$).
- **Majority voting closes the gap:** `llama31-8b` starts significantly behind at $N=1$ (`86.75%`), then catches the top group at $N=20$ (`95.50%`, all top-4 pairwise $p \ge 0.148$). Meanwhile `mistral-7b` jumps **+25.97 pp** and keeps climbing past $N=20$.
- **Token sweet spot:** `qwen25-7b` at $N=3$ (`1,277` tok/Q, `95.25%`) matches `llama31-8b` at $N=20$ (`6,899` tok/Q, `95.50%`) using **5.4× fewer tokens**.

![GSM8K Accuracy Scaling Curve](results/analysis/figures/multi_model_comparison.png)

![GSM8K Accuracy vs Token Cost](results/analysis/figures/multi_model_accuracy_vs_tokens.png)

<details>
<summary><b>More GSM8K & paired statistical details (marginal gain bars & p-value table)</b></summary>

![GSM8K Marginal Accuracy Gains](results/analysis/figures/multi_model_marginal_gain.png)

| Benchmark | Model | $1 \to 3$ | $3 \to 5$ | $5 \to 10$ | $10 \to 20$ | Saturation Point |
|---|---|---:|---:|---:|---:|---|
| GSM8K | `gemma2-9b` | `+0.83 pp` ($p=0.0002$) | `+0.28 pp` (ns) | `-0.02 pp` (ns) | `+0.04 pp` (ns) | **$N=3$** |
| GSM8K | `qwen25-7b` | `+1.52 pp` ($p=0.0001$) | `+0.57 pp` ($p=0.0001$) | `+0.36 pp` ($p=0.0112$) | `+0.08 pp` (ns) | **$N=10$** |
| GSM8K | `phi4-mini` | `+2.77 pp` ($p=0.0001$) | `+1.15 pp` ($p=0.0001$) | `+0.57 pp` ($p=0.0136$) | `-0.36 pp` (ns) | **$N=10$** |
| GSM8K | `llama31-8b` | `+4.34 pp` ($p=0.0001$) | `+2.12 pp` ($p=0.0001$) | `+1.50 pp` ($p=0.0001$) | `+0.79 pp` (ns) | **$N=10$** |
| GSM8K | `mistral-7b` | `+7.52 pp` ($p=0.0001$) | `+7.92 pp` ($p=0.0001$) | `+6.68 pp` ($p=0.0001$) | `+3.86 pp` ($p=0.0003$) | **> $N=20$** |
| MATH-500 | `phi4-mini` | `+5.38 pp` ($p=0.0001$) | `+4.55 pp` ($p=0.0001$) | `+3.58 pp` ($p=0.0001$) | `+0.51 pp` (ns) | **$N=10$** |
| MATH-500 | `qwen25-7b` | `+3.08 pp` ($p=0.0001$) | `+2.39 pp` ($p=0.0001$) | `+1.89 pp` ($p=0.0001$) | `+1.08 pp` (ns) | **$N=10$** |
| MATH-500 | `llama31-8b` | `+5.13 pp` ($p=0.0001$) | `+4.30 pp` ($p=0.0001$) | `+4.72 pp` ($p=0.0001$) | `+2.09 pp` ($p=0.0310$) | **> $N=20$** |
| MATH-500 | `mistral-7b` | `+1.17 pp` ($p=0.0001$) | `+2.07 pp` ($p=0.0001$) | `+2.60 pp` ($p=0.0001$) | `+2.04 pp` ($p=0.0194$) | **> $N=20$** |

Full paired numbers: [reports/results_summary.md](reports/results_summary.md) & [reports/research_report.md](reports/research_report.md).

</details>

---

## How the System Is Implemented

The pipeline in [`src/inference_budget/`](src/inference_budget/) and [`scripts/`](scripts/) runs in 6 clean stages:

1. **Benchmark Configuration ([`config.py`](src/inference_budget/config.py), [`config.yaml`](config/config.yaml)):**
   `apply_benchmark_config` isolates dataset paths, output folders (`results/` vs. `results/math500/`), and token limits (`1024` vs. `2048`), while keeping all Hugging Face, PyTorch, Matplotlib, and temp caches inside `.cache/`.
2. **Dataset Sampling ([`dataset.py`](src/inference_budget/dataset.py)):**
   Freezes 200 GSM8K problems (`seed=42`) and 200 level-stratified MATH-500 problems (`select_math500_questions`) into [`data/processed/`](data/processed/).
3. **Resumable Inference ([`run_ollama.py`](scripts/run_ollama.py), [`run_hf_local.py`](scripts/run_hf_local.py)):**
   Sends the fixed zero-shot prompt ([`prompts/math_reasoning.txt`](prompts/math_reasoning.txt)) 20 times per question (`temperature=0.7`, `top_p=1.0`), flushing each JSONL record immediately so interrupted runs resume automatically.
4. **Answer Extraction & Math Normalization ([`parsing.py`](src/inference_budget/parsing.py)):**
   Extracts `FINAL_ANSWER:` / `####` / `\boxed{}` predictions, then canonicalizes either exact numbers (`normalize_answer` for GSM8K) or LaTeX expressions, fractions, and tuples (`normalize_math_answer` + exact `Fraction` equivalence for MATH-500).
5. **Ordering-Averaged Voting & Token Tracking ([`voting.py`](src/inference_budget/voting.py), [`evaluation.py`](src/inference_budget/evaluation.py)):**
   Validates data integrity (`check_result_integrity`), sorts by `generation_id`, computes exact pass@1 at $N=1$, averages deterministic plurality votes (`majority_vote` earliest-occurrence tie-break) across **200 permutations**, and totals prompt + completion tokens.
6. **Paired Statistics & Plotting ([`analysis.py`](src/inference_budget/analysis.py)):**
   Computes 10,000-resample question-level bootstrap CIs, two-sided paired sign-flip permutation p-values, pairwise model tests, and annotated scaling/token/gain figures.

<details>
<summary><b>Models evaluated & data provenance</b></summary>

| Config Key | Hugging Face Repo | Ollama Tag (`Q4_K_M`) | Params | Benchmarks |
|---|---|---|---:|---|
| `qwen25-7b` | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5:7b` | 7.6B | GSM8K, MATH-500 |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `phi4-mini` | 3.8B | GSM8K, MATH-500 |
| `llama31-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `llama3.1:8b` | 8.0B | GSM8K, MATH-500 |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `mistral` | 7.2B | GSM8K, MATH-500 |
| `gemma2-9b` | `google/gemma-2-9b-it` | `gemma2:9b` | 9.2B | GSM8K |

- All Mistral completions recorded Ollama tag `mistral` (`Mistral-7B-Instruct-v0.3`).
- On GSM8K `qwen25-7b`, questions 1–5 (`100` completions) came from `Qwen/Qwen2.5-7B-Instruct` and questions 6–200 (`3,900`) from `qwen2.5:7b`.
- On MATH-500 `llama31-8b`, 4 retried `Connection error.` lines were cleaned leaving 4,000 valid completions.

</details>

---

## Quick Start

### 1. Setup & Verify Offline (89 Tests)
```powershell
git clone https://github.com/tanaypatel01032005/inference-budget-study.git
cd inference-budget-study
powershell -ExecutionPolicy Bypass -File scripts/setup_isolated_env.ps1   # Linux/macOS: bash scripts/setup_isolated_env.sh
.\venv\Scripts\Activate.ps1

pytest -q
python scripts/run_mock.py --questions 20 --generations 50
```

### 2. Re-run Evaluation & Plots (From Saved Outputs)
```powershell
python scripts/evaluate.py --benchmark math500 --all-models
python scripts/analyze.py --benchmark math500 --all-models

python scripts/evaluate.py --benchmark gsm8k --all-models
python scripts/analyze.py --benchmark gsm8k --all-models
```

<details>
<summary><b>Optional: Re-run model generation from scratch (Ollama / Hugging Face)</b></summary>

```powershell
# Terminal 1 — Isolated Ollama server
$env:OLLAMA_MODELS = "$PWD\.cache\ollama"; $env:OLLAMA_NUM_PARALLEL = "4"; ollama serve

# Terminal 2 — Download dataset (already frozen) & generate completions
python scripts/download_dataset.py --benchmark math500 --force
python scripts/run_ollama.py --benchmark math500 --model phi4-mini --workers 4
# Or Hugging Face 4-bit / vLLM:
python scripts/run_hf_local.py --benchmark math500 --all --batch-size 8 --quantization 4bit
```

</details>

### Key Files
- **Reports:** [research_report.md](reports/research_report.md) · [methodology.md](reports/methodology.md) · [math500_results_summary.md](reports/math500_results_summary.md) · [results_summary.md](reports/results_summary.md)
- **Code & Tests:** [`src/inference_budget/`](src/inference_budget/) · [`scripts/`](scripts/) · [`tests/`](tests/) (`89` tests)
