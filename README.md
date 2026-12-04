# Inference Budget Study

> **Does generating multiple answers and taking a majority vote make an LLM better at math—and when does extra compute stop paying off?**

## About

**Inference Budget Study** is a controlled, reproducible empirical study measuring how **inference-time scaling** (specifically **self-consistency / majority voting**) affects mathematical reasoning accuracy across **5 independent open-weight LLM families**.

When solving multi-step math problems, an LLM can sample **1 answer** ($N=1$) or sample **$N$ independent reasoning paths** at temperature `0.7` and pick the most frequent final answer ($N \in \{1, 3, 5, 10, 20\}$). Generating more answers increases inference cost linearly ($N\times$ tokens and latency), raising two practical questions:

1. **How much accuracy does majority voting actually recover** as the generation budget $N$ grows?
2. **At what budget $N$ does extra compute hit diminishing returns** across different model families and baseline skill levels?

To answer this fairly without confounding variables, all **5 models** (`qwen25-7b` 7.6B, `phi4-mini` 3.8B, `gemma2-9b` 9.2B, `llama31-8b` 8.0B, and `mistral-7b` 7.2B) are evaluated on the exact same frozen **200-question GSM8K** test sample using an identical prompt template, identical sampling hyperparameters, expectation/averaging over **200 completion orderings** per question, deterministic tie-breaking, and paired statistical tests (**20,000 completions total**).

### Novelty: Problem → Solution

- **Eliminating Ordering Luck:** Single-pass or single-seed evaluations can flip model rankings by chance (e.g., `phi4-mini` appearing ahead of `qwen25-7b` at $N=1$ under `seed=42`). Computing exact $N=1$ expectations and averaging across **200 seeded permutations** per question removes sampling-order artifacts.
- **Pinpointing Exact Compute Saturation:** Rather than guessing where majority voting plateaus, question-aligned paired tests isolate the exact budget where marginal gains turn statistically flat—showing that saturation is **family-specific** (`gemma2-9b` by $N=3$, `qwen25-7b` / `phi4-mini` / `llama31-8b` by $N=10$, while `mistral-7b` remains unsaturated at $N=20$ with a **+25.97 pp** climb).
- **Compute-Normalized "Small Beats Big" Parity:** Evaluating accuracy against total generated tokens reveals that smart inference-time budgeting outperforms brute-force scaling—a **3.8B** model (`phi4-mini` at $N=5$) reaches statistical parity with **7.6B–9.2B** models while using **4.2×–5.4× fewer tokens** than an uncalibrated $N=20$ run.

---

## Key Results (200 Questions × 20 Generations × 5 Models = 20,000 Completions)

All accuracies below are **exact expectations at $N=1$** (mean correctness across all 20 generations per question) and **averaged across 200 permutations** per question for $N \in \{3, 5, 10, 20\}$:

| Model | Family | Params | Parse Rate | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Gain ($1 \to 20$) & Paired $p$ | Mean Tokens ($N=20$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25-7b` | Qwen 2.5 (Alibaba) | 7.6B | 100.0% | **93.72%** | **95.25%** | **95.82%** | **96.18%** | **96.26%** | +2.53 pp ($p=0.0001$) | 8,515 |
| `phi4-mini` | Phi-4 (Microsoft) | 3.8B | 99.9% | 91.38% | 94.14% | 95.29% | 95.87% | 95.50% | +4.12 pp ($p=0.0001$) | 6,507 |
| `llama31-8b` | Llama 3.1 (Meta) | 8.0B | 98.3% | 86.75% | 91.09% | 93.21% | 94.71% | 95.50% | +8.75 pp ($p=0.0001$) | 6,899 |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | 99.9% | 92.37% | 93.20% | 93.48% | 93.46% | 93.50% | +1.13 pp ($p=0.0522$) | 5,751 |
| `mistral-7b` | Mistral (Mistral AI) | 7.2B | 99.9% | 51.22% | 58.75% | 66.67% | 73.34% | **77.20%** | **+25.97 pp** ($p=0.0001$) | 7,824 |

### Main Takeaways
1. **`qwen25-7b` leads across all budgets (reversing single-ordering variance):** Averaging over 200 orderings shows `qwen25-7b` (`93.72% -> 96.26%`) consistently leads every budget $N$. A single-permutation estimate (`seed=42`) previously showed `phi4-mini` ahead at $N=1$ (`93.0%` vs `90.5%`), which was an artifact of one permutation draw rather than a real baseline advantage (`91.38%` vs `93.72%`, paired $p=0.0582$).
2. **Paired tests pinpoint exact saturation thresholds:**
   - **`gemma2-9b` saturates first (by $N=3$):** Gains are significant from `1->3` (`+0.83 pp`, $p=0.0002$), then flatten at `3->5` (`+0.28 pp`, $p=0.0975$), `5->10` (`-0.02 pp`, $p=0.8763$), and `10->20` (`+0.04 pp`, $p=0.8978$).
   - **`qwen25-7b`, `phi4-mini`, and `llama31-8b` saturate by $N=10$:** All three show statistically significant paired gains at `5->10` (`+0.36 pp`, $p=0.0112$; `+0.57 pp`, $p=0.0136$; `+1.50 pp`, $p=0.0001$), then plateau from `10->20` (`+0.08 pp`, $p=0.4104$; `-0.36 pp`, $p=0.2078$; `+0.79 pp`, $p=0.1153$).
   - **`mistral-7b` remains unsaturated at $N=20$:** Every budget step yields a highly significant gain, including `10->20` (`+3.86 pp`, $p=0.0003$), climbing **+25.97 pp** overall.
3. **Majority voting erases `llama31-8b`'s baseline gap, and 3.8B `phi4-mini` matches 7B–9B peers:** At $N=1$, `llama31-8b` significantly trails the top 3 models by `-4.62` to `-6.98 pp` ($p \le 0.0003$). By $N=20$ (`95.50%`), pairwise differences among `qwen25-7b`, `phi4-mini`, `llama31-8b`, and `gemma2-9b` are all statistically non-significant ($p \ge 0.1476$). Notably, `phi4-mini` (3.8B) reaches statistical parity with 7.6B–9.2B models at less than half the parameter count.
4. **Token compute cost highlights verbosity trade-offs:** Because `qwen25-7b` (`426` tok/gen) is ~1.5× more verbose than `gemma2-9b` (`288` tok/gen), cost-per-accuracy shifts horizontally: `qwen25-7b` at $N=3$ (`1,277` tok/Q, `95.25%`) and `phi4-mini` at $N=5$ (`1,627` tok/Q, `95.29%`) match `llama31-8b` at $N=20$ (`6,899` tok/Q, `95.50%`) using **4.2×–5.4× fewer tokens**.

### Visual Results

#### 1. Accuracy Scaling Curve Across All 5 Models (Line Chart)
![Inference-Time Scaling Across Model Families](results/analysis/figures/multi_model_comparison.png)

#### 2. Accuracy vs. Total Token Compute Budget
![Accuracy vs. Token Compute Budget Across Model Families](results/analysis/figures/multi_model_accuracy_vs_tokens.png)

#### 3. Marginal Accuracy Gain Across Models by Budget Transition (Grouped Bar Chart)
![Marginal Accuracy Gain Across Models by Budget Transition](results/analysis/figures/multi_model_marginal_gain.png)

Full data tables, paired marginal gains, pairwise between-model tests, and individual model figures are stored in `results/analysis/` (`multi_model_summary.csv`, `multi_model_marginal_gains.csv`, `multi_model_paired_tests.csv`, `multi_model_summary.json`) and [reports/results_summary.md](reports/results_summary.md).

---

## Experimental Design

| Parameter | Value | Notes |
|---|---|---|
| **Benchmark** | GSM8K (`main`, `test` split) | Grade-school math word problems |
| **Sample Size** | `200` questions | Sampled without replacement (`random_seed: 42`) |
| **Generations / Question** | `20` independent completions | `4,000` completions per model (`20,000` total) |
| **Evaluated Budgets ($N$)** | `[1, 3, 5, 10, 20]` | Exact $N=1$ mean; averaged across `200` permutations (`seed: 42 + question_id`) |
| **Sampling Settings** | `temperature: 0.7`, `top_p: 1.0`, `max_tokens: 1024` | Identical across all 5 models |
| **Prompt Template** | [prompts/math_reasoning.txt](prompts/math_reasoning.txt) | Zero-shot step-by-step reasoning ending with `FINAL_ANSWER: <answer>` |
| **Aggregation** | Plurality / majority voting | Deterministic earliest-occurrence tie-breaker |
| **Statistical Inference** | Paired bootstrap CIs & permutation tests | `10,000` question-aligned resamples & sign-flip permutations (`seed: 42`) |

### Models Evaluated (5 Distinct Families)

| Config Name | Hugging Face Repo | Ollama Tag | Family | Params |
|---|---|---|---|---:|
| `qwen25-7b` | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5:7b` | Qwen 2.5 (Alibaba) | 7.6B |
| `llama31-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `llama3.1:8b` | Llama 3.1 (Meta) | 8.0B |
| `gemma2-9b` | `google/gemma-2-9b-it` | `gemma2:9b` | Gemma 2 (Google) | 9.2B |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `phi4-mini` | Phi-4 (Microsoft) | 3.8B |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `mistral` | Mistral (Mistral AI) | 7.2B |

> **Provenance note:** Raw JSONL response metadata verified that all 4,000 completions in the Mistral run recorded `"model": "mistral"` (Ollama `mistral:latest` / Mistral-7B-Instruct-v0.3, 7.2B), so the earlier `ministral-8b` (`ministral-3:8b`) label was corrected to `mistral-7b`. In `qwen25-7b_results.jsonl`, questions `1–5` (`100` completions) recorded `"Qwen/Qwen2.5-7B-Instruct"` while questions `6–200` (`3,900` completions) recorded `"qwen2.5:7b"`.

---

## Pipeline Overview

```text
GSM8K Test Split (1,319 questions)
  │  (random sample, seed=42)
  ▼
data/processed/gsm8k_test_200.csv (200 questions)
  │  (20 independent stochastic generations/question via Ollama or Hugging Face)
  ▼
results/raw/<model>_results.jsonl (4,000 completions/model)
  │  (answer extraction, normalization, integrity checks)
  ▼
results/parsed/<model>_generations.csv
  │  (200 seeded permutations, exact N=1 expectation, majority vote & tokens at N=1,3,5,10,20)
  ▼
results/final/<model>_evaluation.csv & _evaluation_long.csv
  │  (10,000x bootstrap CIs, paired tests, token efficiency, comparison figures)
  ▼
results/analysis/ & reports/results_summary.md
```

---

## Reproducibility Guide

Everything needed to reproduce the environment, dataset, inference runs, evaluation, and figures is contained inside this repository. All caches (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `MPLCONFIGDIR`, temp files) are automatically pinned inside `.cache/` so nothing leaks outside the project directory.

### 1. Create an Isolated Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/tanaypatel01032005/inference-budget-study.git
cd inference-budget-study
powershell -ExecutionPolicy Bypass -File scripts/setup_isolated_env.ps1
.\venv\Scripts\Activate.ps1
$env:PYTHONNOUSERSITE = "1"
```

**Linux / WSL2:**
```bash
git clone https://github.com/tanaypatel01032005/inference-budget-study.git
cd inference-budget-study
bash scripts/setup_isolated_env.sh
source venv/bin/activate
export PYTHONNOUSERSITE=1
```

### 2. Verify Installation Offline (Tests & Mock Run)

```powershell
pytest -q
python scripts/run_mock.py --questions 20 --generations 50
```

### 3. Prepare Dataset

The frozen 200-question sample is already committed at `data/processed/gsm8k_test_200.csv` with its seed record in `data/metadata/dataset_metadata.json`. To regenerate it from Hugging Face `gsm8k`:

```powershell
python scripts/download_dataset.py --force
```

### 4. Generate Model Completions (Choose Backend)

#### Option A — Local GPU via Ollama (Recommended for 8 GB GPUs like RTX 4060)

1. Start an isolated Ollama server in Terminal 1:
   ```powershell
   $env:OLLAMA_MODELS = "$PWD\.cache\ollama"
   $env:OLLAMA_NUM_PARALLEL = "4"
   ollama serve
   ```
2. Pull models and run in Terminal 2 (use `--workers 2` / `OLLAMA_NUM_PARALLEL=2` or `1` for `gemma2:9b` on 8 GB VRAM; every run auto-resumes if interrupted):
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull phi4-mini
   ollama pull llama3.1:8b
   ollama pull mistral
   ollama pull gemma2:9b

   python scripts/run_ollama.py --model qwen25-7b --workers 4
   python scripts/run_ollama.py --model phi4-mini --workers 4
   python scripts/run_ollama.py --model llama31-8b --workers 4
   python scripts/run_ollama.py --model mistral-7b --workers 4
   python scripts/run_ollama.py --model gemma2-9b --workers 1
   ```

#### Option B — Direct Hugging Face (`transformers` 4-bit or `vllm`)

Set `HF_TOKEN=hf_...` in `.env` (for gated models `llama31-8b`, `gemma2-9b`), then run:
```powershell
python scripts/run_hf_local.py --all --batch-size 8 --quantization 4bit
# Or with vLLM on Linux:
python scripts/run_hf_local.py --all --backend vllm --batch-size 32
```

### 5. Evaluate & Generate Figures

```powershell
python scripts/evaluate.py --all-models
python scripts/analyze.py --all-models
```

All individual and multi-model CSVs, JSON summaries, PNG figures, and `reports/results_summary.md` will be regenerated deterministically from `results/raw/`.

### 6. Run Harder Competition-Math Extension (`MATH-500`)

The repository also includes a stratified 200-problem sample from `HuggingFaceH4/MATH-500` (`data/processed/math500_test_200.csv`, balanced across difficulty Levels 1–5 and all 7 subjects) with LaTeX/fraction normalization (`answer_mode: math`, `max_tokens: 2048`) and isolated outputs under `results/math500/`.

Run on your GPU machine (e.g., RTX 4060 with Ollama):

```powershell
# Dataset is already committed; to regenerate:
python scripts/download_dataset.py --benchmark math500 --force

# Generate 20 completions/question across all 5 models (run gemma2:9b with --workers 1 on 8 GB VRAM):
python scripts/run_ollama.py --benchmark math500 --model qwen25-7b --workers 4
python scripts/run_ollama.py --benchmark math500 --model phi4-mini --workers 4
python scripts/run_ollama.py --benchmark math500 --model llama31-8b --workers 4
python scripts/run_ollama.py --benchmark math500 --model mistral-7b --workers 4
python scripts/run_ollama.py --benchmark math500 --model gemma2-9b --workers 1

# Evaluate & generate paired tests + all plots (outputs in results/math500/ & reports/math500_results_summary.md):
python scripts/evaluate.py --benchmark math500 --all-models
python scripts/analyze.py --benchmark math500 --all-models
```

---

## Repository Structure

```text
inference-budget-study/
├── README.md                          # Project overview, results, and reproducibility guide
├── requirements.txt                   # Core Python dependencies
├── pytest.ini                         # Pytest configuration (local temp dir)
├── .env.example                       # Environment template (HF_TOKEN)
├── config/
│   └── config.yaml                    # Hyperparameters, seeds, models, and paths
├── prompts/
│   └── math_reasoning.txt             # Fixed mathematical reasoning prompt template
├── data/
│   ├── processed/
│   │   ├── gsm8k_test_200.csv         # Frozen 200-question GSM8K sample (seed=42)
│   │   └── math500_test_200.csv       # Frozen stratified 200-question MATH-500 sample (Levels 1-5)
│   └── metadata/                      # Dataset selection metadata (GSM8K & MATH-500)
├── src/inference_budget/
│   ├── config.py                      # Config, env loader, isolated cache configuration
│   ├── dataset.py                     # GSM8K loader, question sampler, gold answer parser
│   ├── prompting.py                   # Prompt template loader and formatter
│   ├── parsing.py                     # Answer extraction and numerical normalization
│   ├── voting.py                      # Deterministic plurality voting and tie-breaking
│   ├── evaluation.py                  # Integrity checks, seeded shuffle, multi-N evaluation
│   └── analysis.py                    # Bootstrap CIs, marginal gains, single/multi-model plots
├── scripts/
│   ├── setup_isolated_env.ps1         # Isolated Windows venv + CUDA setup
│   ├── setup_isolated_env.sh          # Isolated Linux/WSL venv setup
│   ├── download_dataset.py            # GSM8K sampler
│   ├── run_ollama.py                  # Concurrent resumable Ollama runner
│   ├── run_hf_local.py                # Resumable Hugging Face (transformers/vLLM) runner
│   ├── evaluate.py                    # Single or multi-model evaluation CLI
│   ├── analyze.py                     # Single or multi-model CI & plotting CLI
│   └── run_mock.py                    # Offline pipeline smoke simulator
├── tests/                             # Unit & integration test suite (89 tests)
├── results/
│   ├── raw/                           # Raw JSONL completions per model
│   ├── parsed/                        # Parsed answers per model
│   ├── final/                         # Wide & long evaluation tables
│   └── analysis/                      # Summary CSVs, JSONs, and figures/
└── reports/
    ├── methodology.md                 # Formal experimental methodology
    ├── results_summary.md             # Auto-generated multi-model summary table
    └── research_report.md             # Written research report
```
