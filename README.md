# Inference Budget Study

> **Does generating multiple answers and taking a majority vote make an LLM better at math—and when does extra compute stop paying off?**

A controlled, reproducible empirical study of **inference-time scaling** (self-consistency / majority voting across $N \in \{1, 3, 5, 10, 20\}$) across **2 benchmarks (`GSM8K` + `MATH-500`)**, **5 open-weight model families**, and **36,000 completions**—evaluated with **200-ordering averaging**, **token-cost accounting**, and **question-aligned paired permutation tests**.

**Quick Jump:** [About](#about) · [Novelty](#novelty-problem--solution) · [Real-World Applications](#real-world-applications--benefits) · [Key Takeaways](#key-takeaways) · [MATH-500 (Hard Math)](#math-500-results-competition-math--4-models) · [GSM8K (Baseline Math)](#gsm8k-results-grade-school-math--5-models) · [Paired Tests](#paired-statistical-significance) · [Implementation](#system-architecture--implementation) · [Reproducibility](#reproducibility-guide)

---

## About

When solving multi-step math problems, an LLM can spend compute on a **single pass** ($N=1$) or sample **$N$ independent reasoning paths** at `temperature = 0.7` and select the most frequent final answer (**majority voting / self-consistency**). Because inference cost scales linearly with $N$ ($N\times$ tokens and latency), two practical questions arise:

1. **How much accuracy does majority voting recover** as the generation budget $N$ increases from $1 \to 20$?
2. **Where do extra generations hit diminishing returns**, and how does that threshold shift between **grade-school arithmetic (`GSM8K`)** and **competition mathematics (`MATH-500`)**?

To eliminate confounding variables, every benchmark uses a frozen **200-question sample** (`seed=42`), identical prompts and sampling settings, **200-permutation ordering averaging** (exact expectation at $N=1$), deterministic earliest-occurrence tie-breaking, cumulative **prompt + completion token tracking**, and **10,000-resample paired bootstrap CIs & sign-flip permutation tests**.

### Novelty: Problem → Solution

- **Eliminating Ordering Luck:** Single-pass or single-seed evaluations can flip model rankings by chance (e.g., `phi4-mini` appearing ahead of `qwen25-7b` at $N=1$ on GSM8K under `seed=42`). Computing exact $N=1$ expectations and averaging across **200 seeded permutations** per question removes sampling-order artifacts.
- **Pinpointing Exact Compute Saturation:** Rather than guessing where majority voting plateaus, question-aligned paired tests isolate the exact budget where marginal gains turn statistically flat—showing that saturation shifts with **family and difficulty** (on GSM8K, `gemma2-9b` by $N=3$ and top peers by $N=10$; on `MATH-500`, `llama31-8b` and `mistral-7b` still scale significantly through $N=20$).
- **Compute-Normalized "Small Beats Big" Parity:** Evaluating accuracy against total generated tokens reveals that smart inference-time budgeting outperforms brute-force scaling—a **3.8B** model (`phi4-mini`) reaches parity with **7.6B–9.2B** models on GSM8K, and on `MATH-500` overtakes **7.6B** `qwen25-7b` at $N=10$–$20$ (`61.79%`/`62.30%` vs `61.64%`) using up to **2.5× fewer tokens**.

---

## Real-World Applications & Benefits

Understanding how accuracy scales with sampled generations ($N$) and token expenditure translates directly into production engineering decisions:

1. **Inference Cost Optimization (LLM FinOps & Latency Budgets):**
   Running $N=20$ everywhere wastes 2×–4× GPU compute on queries where accuracy already plateaus by $N=5$–$10$ (saving ~50%–75% of token cost and serving capacity without losing statistically significant accuracy). On `MATH-500`, picking `phi4-mini` at $N=10$ (`61.79%`, `6,085` tok/Q) over `qwen25-7b` at $N=20$ (`61.64%`, `15,054` tok/Q) yields higher accuracy at **2.5× lower token cost**.
2. **Edge & Local GPU Deployment ("Small Beats Big"):**
   Small quantized models (`3.8B` `phi4-mini` in `Q4_K_M`, ~2.5 GB VRAM) combined with moderate test-time voting ($N=5$–$10$) match or exceed `7B–9B` models on standard 8 GB consumer GPUs and edge hardware—allowing teams to deploy smaller models without buying larger GPUs.
3. **Difficulty-Aware Compute Routing (Adaptive Test-Time Compute):**
   The inverted-U gain curve across difficulty tiers shows routers should **allocate $N$ dynamically**: use $N=1$–$3$ for routine arithmetic (`GSM8K`-level), scale to $N=10$ for intermediate multi-step problems (`MATH` Levels 2–3, where consensus delivers **+19 to +26 pp** gains), and escalate frontier problems (`Level 5`, <30% pass@1) to tool-use or step verifiers rather than burning tokens on unguided resampling.
4. **EdTech, Tutoring & Financial/Engineering Reasoning:**
   In domains where occasional arithmetic or sign slips derail multi-step derivations (grading assistants, quantitative QA, code-free math solvers), self-consistency turns brittle single-pass generation (`86.8%` on `llama31-8b`) into reliable consensus (**95.5%**).
5. **Rigorous LLM Evaluation Practice:**
   The pipeline demonstrates how single-ordering evaluations can produce misleading model rankings, giving evaluation teams a drop-in statistical blueprint (ordering averaging + question-aligned paired permutation tests + token accounting).

---

## Key Takeaways

| Question | Finding Across `GSM8K` (20,000 gens) & `MATH-500` (16,000 gens) |
|---|---|
| **1. Does harder math change the winner?** | **Yes.** On `MATH-500`, `qwen25-7b` leads at $N=1$ (`53.20%` vs `48.28%`, $p=0.0164$), but 3.8B `phi4-mini` surges **+14.03 pp** to overtake it by $N=10$–$20$ (**`62.30%`** vs `61.64%`) using **19% fewer tokens**. |
| **2. Where do models saturate?** | On **GSM8K**, strong models (`>90%`) plateau early: `gemma2-9b` by **$N=3$** and `qwen25-7b`/`phi4-mini`/`llama31-8b` by **$N=10$**. On **MATH-500**, saturation shifts rightward: `llama31-8b` (**+16.24 pp**) and `mistral-7b` (**+7.89 pp**) still gain significantly from $N=10 \to 20$ ($p \le 0.031$). |
| **3. How does difficulty (Level 1–5) affect scaling?** | Scaling forms an **inverted-U**: `phi4-mini` & `llama31-8b` gain **+19.2 to +25.7 pp** on **Level 2–3**, whereas on Olympiad-hard **Level 5** (<30% baseline), gains compress to **+3.3 to +10.1 pp** because rare right answers struggle to outvote recurring errors. |
| **4. What gives the best accuracy per token?** | On **MATH-500**, `phi4-mini` at $N=10$ (`61.79%`, `6,085` tok/Q) outperforms `qwen25-7b` at $N=20$ (`61.64%`, `15,054` tok/Q) with **2.5× fewer total tokens**. On **GSM8K**, `qwen25-7b` at $N=3$ (`95.25%`, `1,277` tok/Q) matches `llama31-8b` at $N=20$ (`95.50%`, `6,899` tok/Q) with **5.4× fewer tokens**. |
| **5. Why average orderings?** | Evaluating on a single arbitrary permutation (`seed=42`) had flipped `phi4-mini` (`93.0%`) above `qwen25-7b` (`90.5%`) at GSM8K $N=1$. Averaging over **200 orderings** proves `qwen25-7b` leads every GSM8K budget (`93.72% -> 96.26%`). |

---

## MATH-500 Results (Competition Math — 4 Models)

> **Workload:** `200` stratified Level 1–5 questions × `20` generations × `4` models (`qwen25-7b`, `phi4-mini`, `llama31-8b`, `mistral-7b`) = **`16,000` completions** (`max_tokens: 2048`).  
> *Note: `gemma2-9b` was omitted from `MATH-500` to focus GPU compute on the top-scaling families.*

| Model | Params | Parse Rate | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Gain ($1 \to 20$) & Paired $p$ | Mean Tokens ($N=20$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `phi4-mini` | 3.8B | 97.5% | 48.28% | 53.65% | 58.21% | **61.79%** | **62.30%** | **+14.03 pp** ($p=0.0001$) | **12,173** |
| `qwen25-7b` | 7.6B | **98.7%** | **53.20%** | **56.28%** | **58.67%** | 60.56% | 61.64% | +8.44 pp ($p=0.0001$) | 15,054 |
| `llama31-8b` | 8.0B | 88.2%* | 38.70% | 43.83% | 48.13% | 52.85% | 54.94% | **+16.24 pp** ($p=0.0001$) | 15,834 |
| `mistral-7b` | 7.2B | 98.3% | 9.70% | 10.87% | 12.94% | 15.55% | 17.59% | +7.89 pp ($p=0.0001$) | 13,003 |

*\*`423` of `473` unparseable `llama31-8b` outputs (`10.6%` of 4,000) hit the `2,048`-token ceiling (`finish_reason="length"`), compared to `31` (`0.8%`) for `qwen25-7b` and `60` (`1.5%`) for `phi4-mini`.*

### Scaling Across Difficulty Tiers (`Level 1` Easy → `Level 5` Olympiad)

| Difficulty Level ($n$ questions) | `phi4-mini` ($1 \to 20$) | `qwen25-7b` ($1 \to 20$) | `llama31-8b` ($1 \to 20$) | `mistral-7b` ($1 \to 20$) |
|---|---:|---:|---:|---:|
| **Level 1** ($n=17$) | 77.4% → 82.4% (`+5.0`) | 72.4% → 76.5% (`+4.1`) | 76.2% → 88.2% (`+12.1`) | 27.4% → 44.3% (`+16.9`) |
| **Level 2** ($n=36$) | 78.1% → **97.2%** (`+19.2`) | 74.6% → 79.3% (`+4.7`) | 70.4% → 86.1% (`+15.7`) | 22.6% → 37.0% (`+14.4`) |
| **Level 3** ($n=42$) | 63.8% → 83.3% (`+19.5`) | 69.8% → 83.3% (`+13.6`) | 43.3% → 69.0% (**`+25.7`**) | 7.1% → 18.1% (`+11.0`) |
| **Level 4** ($n=51$) | 35.3% → 49.1% (`+13.8`) | 43.3% → 53.8% (`+10.5`) | 27.5% → 44.1% (`+16.7`) | 4.5% → 7.1% (`+2.5`) |
| **Level 5** ($n=54$) | 19.4% → 28.8% (`+9.4`) | 29.4% → 35.7% (`+6.4`) | 12.8% → 22.9% (`+10.1`) | 2.4% → 5.8% (`+3.3`) |

### Visual Results (`MATH-500`)

#### 1. Accuracy Scaling Curve ($N=1$ to $20$)
![MATH-500 Inference-Time Scaling Across Model Families](results/math500/analysis/figures/multi_model_comparison.png)

#### 2. Accuracy vs. Total Token Compute Budget
![MATH-500 Accuracy vs Token Budget](results/math500/analysis/figures/multi_model_accuracy_vs_tokens.png)

#### 3. Marginal Accuracy Gain by Transition (`1->3`, `3->5`, `5->10`, `10->20`)
![MATH-500 Marginal Accuracy Gain Across Models](results/math500/analysis/figures/multi_model_marginal_gain.png)

Full `MATH-500` tables and figures: [reports/math500_results_summary.md](reports/math500_results_summary.md) & `results/math500/analysis/`.

---

## GSM8K Results (Baseline Math — 5 Models)

> **Workload:** `200` grade-school math questions × `20` generations × `5` models = **`20,000` completions** (`max_tokens: 1024`).

| Model | Family | Params | Parse Rate | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Gain ($1 \to 20$) & Paired $p$ | Mean Tokens ($N=20$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25-7b` | Qwen 2.5 | 7.6B | 100.0% | **93.72%** | **95.25%** | **95.82%** | **96.18%** | **96.26%** | +2.53 pp ($p=0.0001$) | 8,515 |
| `phi4-mini` | Phi-4 | 3.8B | 99.9% | 91.38% | 94.14% | 95.29% | 95.87% | 95.50% | +4.12 pp ($p=0.0001$) | 6,507 |
| `llama31-8b` | Llama 3.1 | 8.0B | 98.3% | 86.75% | 91.09% | 93.21% | 94.71% | 95.50% | +8.75 pp ($p=0.0001$) | 6,899 |
| `gemma2-9b` | Gemma 2 | 9.2B | 99.9% | 92.37% | 93.20% | 93.48% | 93.46% | 93.50% | +1.13 pp ($p=0.0522$) | **5,751** |
| `mistral-7b` | Mistral | 7.2B | 99.9% | 51.22% | 58.75% | 66.67% | 73.34% | **77.20%** | **+25.97 pp** ($p=0.0001$) | 7,824 |

- **Consensus bridges baseline gaps on GSM8K:** At $N=1$, `llama31-8b` (`86.75%`) significantly trails `qwen25-7b` (`-6.98 pp`, $p=0.0001$), `gemma2-9b` (`-5.63 pp`, $p=0.0002$), and `phi4-mini` (`-4.62 pp`, $p=0.0003$). By $N=20$, all top four models sit within statistical parity ($93.50\%$–$96.26\%$, all pairwise $p \ge 0.1476$).

<details>
<summary><b>Click to expand all 3 GSM8K charts (Scaling Curve, Token Cost, Marginal Gain)</b></summary>

#### 1. Accuracy Scaling Curve (`GSM8K`)
![GSM8K Inference-Time Scaling Across Model Families](results/analysis/figures/multi_model_comparison.png)

#### 2. Accuracy vs. Total Token Compute Budget (`GSM8K`)
![GSM8K Accuracy vs Token Budget](results/analysis/figures/multi_model_accuracy_vs_tokens.png)

#### 3. Marginal Accuracy Gain by Transition (`GSM8K`)
![GSM8K Marginal Accuracy Gain Across Models](results/analysis/figures/multi_model_marginal_gain.png)

</details>

Full `GSM8K` tables and figures: [reports/results_summary.md](reports/results_summary.md) & `results/analysis/`.

---

## Paired Statistical Significance

All transitions use **question-aligned paired bootstrap CIs** (`10,000` resamples) and **two-sided paired sign-flip permutation tests** (`10,000` permutations) across the exact same `200` problems:

| Benchmark | Model | $1 \to 3$ | $3 \to 5$ | $5 \to 10$ | $10 \to 20$ | Reliable Saturation Point |
|---|---|---:|---:|---:|---:|---|
| **GSM8K** | `gemma2-9b` | `+0.83 pp` ($p=0.0002$) | `+0.28 pp` (ns) | `-0.02 pp` (ns) | `+0.04 pp` (ns) | **$N=3$** |
| **GSM8K** | `qwen25-7b` | `+1.52 pp` ($p=0.0001$) | `+0.57 pp` ($p=0.0001$) | `+0.36 pp` ($p=0.0112$) | `+0.08 pp` (ns) | **$N=10$** |
| **GSM8K** | `phi4-mini` | `+2.77 pp` ($p=0.0001$) | `+1.15 pp` ($p=0.0001$) | `+0.57 pp` ($p=0.0136$) | `-0.36 pp` (ns) | **$N=10$** |
| **GSM8K** | `llama31-8b` | `+4.34 pp` ($p=0.0001$) | `+2.12 pp` ($p=0.0001$) | `+1.50 pp` ($p=0.0001$) | `+0.79 pp` (ns) | **$N=10$** |
| **GSM8K** | `mistral-7b` | `+7.52 pp` ($p=0.0001$) | `+7.92 pp` ($p=0.0001$) | `+6.68 pp` ($p=0.0001$) | `+3.86 pp` ($p=0.0003$) | **> $N=20$ (Unsaturated)** |
| **MATH-500** | `phi4-mini` | `+5.38 pp` ($p=0.0001$) | `+4.55 pp` ($p=0.0001$) | `+3.58 pp` ($p=0.0001$) | `+0.51 pp` (ns) | **$N=10$** |
| **MATH-500** | `qwen25-7b` | `+3.08 pp` ($p=0.0001$) | `+2.39 pp` ($p=0.0001$) | `+1.89 pp` ($p=0.0001$) | `+1.08 pp` (ns, $p=0.105$) | **$N=10$** |
| **MATH-500** | `llama31-8b` | `+5.13 pp` ($p=0.0001$) | `+4.30 pp` ($p=0.0001$) | `+4.72 pp` ($p=0.0001$) | `+2.09 pp` ($p=0.0310$) | **> $N=20$ (Unsaturated)** |
| **MATH-500** | `mistral-7b` | `+1.17 pp` ($p=0.0001$) | `+2.07 pp` ($p=0.0001$) | `+2.60 pp` ($p=0.0001$) | `+2.04 pp` ($p=0.0194$) | **> $N=20$ (Unsaturated)** |

*(Full pairwise model tests are saved in `results/analysis/multi_model_paired_tests.csv` and `results/math500/analysis/multi_model_paired_tests.csv`.)*

---

## Experimental Design

### Benchmark Configuration

| Setting | GSM8K | MATH-500 |
|---|---|---|
| **Source Dataset** | `gsm8k` (`main`, `test`, `1,319` items) | `HuggingFaceH4/MATH-500` (`test`, `500` items) |
| **Frozen Sample** | `200` random problems (`seed=42`) | `200` level-stratified problems (`seed=42`) |
| **Generations / Q** | `20` independent (`4,000` / model) | `20` independent (`4,000` / model) |
| **Max Output Tokens** | `1024` | `2048` |
| **Answer Matcher** | `numeric` (exact decimal/integer) | `math` (LaTeX `\boxed`, `\frac`, tuples, rationals) |
| **Sampling** | `temperature: 0.7`, `top_p: 1.0` | `temperature: 0.7`, `top_p: 1.0` |
| **Prompt Template** | [prompts/math_reasoning.txt](prompts/math_reasoning.txt) | [prompts/math_reasoning.txt](prompts/math_reasoning.txt) |
| **Ordering & Stats** | Exact $N=1$, `200` permutations, `10,000` paired bootstrap & sign-flip tests | Same (`seed=42`) |

### Models Evaluated & Provenance

| Config Key | Hugging Face Repo | Ollama Tag (`Q4_K_M`) | Family | Params | Evaluated On |
|---|---|---|---|---:|---|
| `qwen25-7b` | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5:7b` | Qwen 2.5 (Alibaba) | 7.6B | GSM8K, MATH-500 |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `phi4-mini` | Phi-4 (Microsoft) | 3.8B | GSM8K, MATH-500 |
| `llama31-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `llama3.1:8b` | Llama 3.1 (Meta) | 8.0B | GSM8K, MATH-500 |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `mistral` | Mistral (Mistral AI) | 7.2B | GSM8K, MATH-500 |
| `gemma2-9b` | `google/gemma-2-9b-it` | `gemma2:9b` | Gemma 2 (Google) | 9.2B | GSM8K |

> **Provenance notes:** Raw JSONL metadata confirmed all Mistral completions used Ollama tag `mistral` (`Mistral-7B-Instruct-v0.3`, 7.2B), correcting an earlier `ministral-8b` label. On GSM8K `qwen25-7b`, questions 1–5 (`100` rows) recorded `"Qwen/Qwen2.5-7B-Instruct"` and questions 6–200 (`3,900` rows) recorded `"qwen2.5:7b"`. On MATH-500 `llama31-8b`, 4 retried `Connection error.` rows were pruned cleanly leaving 4,000 valid completions.

---

## System Architecture & Implementation

The codebase (`src/inference_budget/` + `scripts/`) is structured as a modular, deterministic 6-stage pipeline with isolated caching and 89 automated unit/integration tests:

1. **Benchmark Configuration & Isolated Environment (`config/config.yaml`, `src/inference_budget/config.py`):**
   `apply_benchmark_config` deep-copies base settings and scopes `dataset`, `generation.max_tokens` (`1024` for `gsm8k`; `2048` for `math500`), and isolated output directories (`results/` vs. `results/math500/`) via `--benchmark`. `configure_isolated_caches` pins `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `MPLCONFIGDIR`, and temp directories inside `.cache/` to prevent polluting global system drives.
2. **Stratified Dataset Sampling (`src/inference_budget/dataset.py`, `scripts/download_dataset.py`):**
   - `gsm8k`: Samples `200` test problems uniformly without replacement (`random_seed=42`) and parses reference answers after `####`.
   - `math500`: Applies largest-remainder proportional stratification (`select_math500_questions`) across difficulty Levels 1–5 of `HuggingFaceH4/MATH-500` (`seed=42`), freezing questions, subjects, levels, and selection indices into `data/processed/` and `data/metadata/`.
3. **Resumable Multi-Backend Generation (`scripts/run_ollama.py`, `scripts/run_hf_local.py`):**
   - Requests are keyed deterministically by `custom_id` (`<benchmark>_q<question_id>_g<gen_id>`). Both runners inspect existing JSONL logs (`load_completed_ids`) and submit only missing/failed items, flushing each record immediately (`out_f.flush()`) for crash-safe resumption.
   - `run_ollama.py` executes concurrent OpenAI-compatible requests (`ThreadPoolExecutor`) against local `Q4_K_M` models; `run_hf_local.py` runs batched `transformers` (`bitsandbytes` NF4 4-bit) or `vLLM` generation using the shared zero-shot template ([prompts/math_reasoning.txt](prompts/math_reasoning.txt)).
4. **Multi-Method Extraction & Dual-Mode Normalization (`src/inference_budget/parsing.py`):**
   - `extract_model_answer` scans responses in priority order (`FINAL_ANSWER:`, `FINAL ANSWER:`, `####`, brace-balanced `\boxed{...}`), taking the **last** non-placeholder match per response.
   - `normalize_answer` (`mode="numeric"`, GSM8K) canonicalizes decimals/integers and strips units without conflating `1/2` and `0.5`.
   - `normalize_math_answer` (`mode="math"`, MATH-500) performs brace-balanced LaTeX unwrapping (`\boxed`, `\text`, `\mathrm`), normalizes `\dfrac`/`\tfrac`/`\left`/`\right`/`\cdot`, expands `\frac12` and `\sqrt2`, strips thousands separators only on pure numeric literals (preserving ordered-pair tuples like `(3,\frac{\pi}{2})`), and evaluates exact `Fraction` equivalence in `answers_match`.
5. **Integrity Validation, Ordering Averaging & Plurality Voting (`src/inference_budget/voting.py`, `src/inference_budget/evaluation.py`, `scripts/evaluate.py`):**
   - `check_result_integrity` asserts exact row cardinality (`200 × 20`), valid `custom_id` bounds, zero duplicates, complete generation coverage per question, and zero unresolved request errors.
   - `run_evaluation` sorts each question's 20 completions by `generation_id` (making evaluation 100% invariant to JSONL file order). At $N=1$, it computes exact order-free expectation across all 20 completions; for $N \in \{3, 5, 10, 20\}$, it averages outcomes and cumulative token usage (`prompt_tokens + completion_tokens`) across `200` permutations seeded by `shuffle_seed + question_id`.
   - `majority_vote` selects the highest-frequency normalized prediction with a deterministic earliest-occurrence tie-breaker while ignoring `None` (unparseable) answers in vote counts without shrinking the 200-question denominator.
6. **Paired Statistical Inference & Visualization (`src/inference_budget/analysis.py`, `scripts/analyze.py`):**
   - Uses the **question** (`n=200`) as the statistical unit: computes `10,000`-resample question-level bootstrap CIs (`bootstrap_accuracy_ci`), within-model paired marginal transition CIs and two-sided paired sign-flip permutation p-values (`compute_paired_marginal_gains`), and pairwise cross-model paired tests at $N \in \{1, 5, 20\}$ (`compute_paired_model_comparisons`).
   - Generates color-consistent, collision-resolved figures (`multi_model_comparison.png`, `multi_model_accuracy_vs_tokens.png`, `multi_model_marginal_gain.png`) plus machine-readable CSV/JSON/Markdown summaries.

---

## Reproducibility Guide

All caches (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `MPLCONFIGDIR`) and temp files stay isolated inside `.cache/`.

### 1. Create an Isolated Environment & Verify Tests

```powershell
# Windows PowerShell (Linux/macOS: bash scripts/setup_isolated_env.sh && source venv/bin/activate)
git clone https://github.com/tanaypatel01032005/inference-budget-study.git
cd inference-budget-study
powershell -ExecutionPolicy Bypass -File scripts/setup_isolated_env.ps1
.\venv\Scripts\Activate.ps1
$env:PYTHONNOUSERSITE = "1"

pytest -q
python scripts/run_mock.py --questions 20 --generations 50
```

### 2. Datasets (Already Frozen in `data/processed/`)

```powershell
python scripts/download_dataset.py --benchmark gsm8k --force
python scripts/download_dataset.py --benchmark math500 --force
```

### 3. Generate Model Completions (Ollama or Hugging Face)

**Option A — Ollama (8 GB+ GPU, auto-resumable):**
```powershell
# Terminal 1
$env:OLLAMA_MODELS = "$PWD\.cache\ollama"
$env:OLLAMA_NUM_PARALLEL = "4"
ollama serve

# Terminal 2 (swap --benchmark gsm8k or math500; use --workers 1 for gemma2:9b on 8 GB VRAM)
ollama pull qwen2.5:7b; ollama pull phi4-mini; ollama pull llama3.1:8b; ollama pull mistral; ollama pull gemma2:9b
python scripts/run_ollama.py --benchmark math500 --model qwen25-7b --workers 4
python scripts/run_ollama.py --benchmark math500 --model phi4-mini --workers 4
python scripts/run_ollama.py --benchmark math500 --model llama31-8b --workers 4
python scripts/run_ollama.py --benchmark math500 --model mistral-7b --workers 4
```

**Option B — Hugging Face (`transformers` 4-bit or `vllm`):**
```powershell
python scripts/run_hf_local.py --benchmark math500 --all --batch-size 8 --quantization 4bit
```

### 4. Evaluate & Generate Paired Statistics and Charts

```powershell
# GSM8K
python scripts/evaluate.py --benchmark gsm8k --all-models
python scripts/analyze.py --benchmark gsm8k --all-models

# MATH-500
python scripts/evaluate.py --benchmark math500 --all-models
python scripts/analyze.py --benchmark math500 --all-models
```

---

## Repository Structure

```text
inference-budget-study/
├── README.md                              # Project overview, GSM8K + MATH-500 findings & guide
├── config/config.yaml                     # Models, hyperparameters, seeds & benchmark paths
├── prompts/math_reasoning.txt             # Zero-shot reasoning prompt template
├── data/
│   ├── processed/
│   │   ├── gsm8k_test_200.csv             # Frozen 200-question GSM8K sample (seed=42)
│   │   └── math500_test_200.csv           # Frozen stratified 200-question MATH-500 sample
│   └── metadata/                          # Selection indices & metadata JSONs
├── src/inference_budget/
│   ├── config.py                          # Config, benchmark scoping, isolated caches
│   ├── dataset.py                         # GSM8K & stratified MATH-500 loaders
│   ├── parsing.py                         # Numeric + LaTeX competition-math answer matching
│   ├── voting.py                          # Deterministic plurality voting & tie-breaking
│   ├── evaluation.py                      # 200-ordering evaluation, token tracking, integrity checks
│   └── analysis.py                        # Paired permutation/bootstrap tests & visualizations
├── scripts/
│   ├── download_dataset.py                # Dataset downloader (--benchmark gsm8k | math500)
│   ├── run_ollama.py                      # Concurrent resumable Ollama runner
│   ├── run_hf_local.py                    # Hugging Face / vLLM runner
│   ├── evaluate.py                        # Multi-model evaluation CLI
│   ├── analyze.py                         # Paired stats, CI & plotting CLI
│   └── run_mock.py                        # Offline end-to-end smoke test
├── tests/                                 # Unit & integration test suite (89 tests)
├── results/
│   ├── parsed/, final/, analysis/         # GSM8K outputs & charts
│   └── math500/{parsed,final,analysis}/   # MATH-500 outputs & charts
└── reports/
    ├── methodology.md                     # Formal experimental protocol
    ├── research_report.md                 # Written GSM8K + MATH-500 report
    ├── results_summary.md                 # Auto-generated GSM8K tables & paired tests
    └── math500_results_summary.md         # Auto-generated MATH-500 tables & paired tests
```
