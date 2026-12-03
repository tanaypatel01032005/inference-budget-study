# Inference Budget Study

> **Does generating multiple answers and taking a majority vote make an LLM better at math—and when does extra compute stop paying off?**

## About

**Inference Budget Study** is a controlled, reproducible empirical study measuring how **inference-time scaling** (specifically **self-consistency / majority voting**) affects mathematical reasoning accuracy across **5 independent open-weight LLM families**.

When solving multi-step math problems, an LLM can sample **1 answer** ($N=1$) or sample **$N$ independent reasoning paths** at temperature `0.7` and pick the most frequent final answer ($N \in \{1, 3, 5, 10, 20\}$). Generating more answers increases inference cost linearly ($N\times$ tokens and latency), raising two practical questions:

1. **How much accuracy does majority voting actually recover** as the generation budget $N$ grows?
2. **At what budget $N$ does extra compute hit diminishing returns** across different model families and baseline skill levels?

To answer this fairly without confounding variables, all **5 models** (`phi4-mini` 3.8B, `qwen25-7b` 7.6B, `gemma2-9b` 9.2B, `llama31-8b` 8.0B, and `ministral-8b` 8.0B) are evaluated on the exact same frozen **200-question GSM8K** test sample using an identical prompt template, identical sampling hyperparameters, nested generation pools, deterministic tie-breaking, and 10,000-sample bootstrap confidence intervals (**20,000 completions total**).

---

## Key Results (200 Questions × 20 Generations × 5 Models = 20,000 Completions)

| Model | Family | Params | Parse Rate | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Total Gain ($N=1 \to 20$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `phi4-mini` | Phi-4 (Microsoft) | 3.8B | 99.9% | **93.00%** | **95.00%** | 95.00% | **96.50%** | 95.50% | +2.50 pp |
| `qwen25-7b` | Qwen 2.5 (Alibaba) | 7.6B | 100.0% | 90.50% | 94.00% | **96.00%** | 96.00% | **96.00%** | +5.50 pp |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | 99.9% | 91.50% | 93.00% | 94.00% | 93.50% | 93.50% | +2.00 pp |
| `llama31-8b` | Llama 3.1 (Meta) | 8.0B | 98.3% | 86.50% | 92.50% | 93.50% | 94.00% | 95.50% | +9.00 pp |
| `ministral-8b` | Ministral (Mistral AI) | 8.0B | 99.9% | 50.00% | 56.50% | 65.00% | 70.50% | **77.00%** | **+27.00 pp** |

### Main Takeaways
1. **Diminishing returns depend on baseline accuracy:**
   - **Strong models (>90% at $N=1$)** (`phi4-mini`, `qwen25-7b`, `gemma2-9b`) saturate by **$N=5$–$10$** (~94%–96.5%). Spending 2×–4× more compute past $N=5$ yields ~0% additional accuracy.
   - **Mid-baseline models (`llama31-8b` at 86.5%)** gain **+9.00 pp** by $N=20$ (**95.50%**), catching `phi4-mini` (`95.50%`) and surpassing `gemma2-9b` (`93.50%`).
   - **Lower-baseline models (`ministral-8b` at 50.0%)** gain **+27.00 pp** by $N=20$ (**77.00%**) and are still climbing steeply.
2. **Pretraining quality outweighs raw parameter count:** `phi4-mini` (3.8B) outperforms `gemma2-9b` (9.2B) and `ministral-8b` (8.0B) across every budget $N$.

### Visual Results

#### 1. Accuracy Scaling Curve Across All 5 Models (Line Chart)
![Inference-Time Scaling Across Model Families](results/analysis/figures/multi_model_comparison.png)

#### 2. Marginal Accuracy Gain Across Models by Budget Transition (Grouped Bar Chart)
![Marginal Accuracy Gain Across Models by Budget Transition](results/analysis/figures/multi_model_marginal_gain.png)

Full data tables and individual model figures are stored in `results/analysis/` (`multi_model_summary.csv`, `multi_model_summary.json`) and [reports/results_summary.md](reports/results_summary.md).

---

## Experimental Design

| Parameter | Value | Notes |
|---|---|---|
| **Benchmark** | GSM8K (`main`, `test` split) | Grade-school math word problems |
| **Sample Size** | `200` questions | Sampled without replacement (`random_seed: 42`) |
| **Generations / Question** | `20` independent completions | `4,000` completions per model (`20,000` total) |
| **Evaluated Budgets ($N$)** | `[1, 3, 5, 10, 20]` | Derived from a single shuffled pool (`shuffle_seed: 42 + question_id`) |
| **Sampling Settings** | `temperature: 0.7`, `top_p: 1.0`, `max_tokens: 1024` | Identical across all 5 models |
| **Prompt Template** | [prompts/math_reasoning.txt](prompts/math_reasoning.txt) | Zero-shot step-by-step reasoning ending with `FINAL_ANSWER: <answer>` |
| **Aggregation** | Plurality / majority voting | Deterministic earliest-occurrence tie-breaker |
| **Uncertainty** | 95% bootstrap confidence intervals | `10,000` question-level resamples (`bootstrap_seed: 42`) |

### Models Evaluated (5 Distinct Families)

| Config Name | Hugging Face Repo | Ollama Tag | Family | Params |
|---|---|---|---|---:|
| `qwen25-7b` | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5:7b` | Qwen 2.5 (Alibaba) | 7.6B |
| `llama31-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `llama3.1:8b` | Llama 3.1 (Meta) | 8.0B |
| `gemma2-9b` | `google/gemma-2-9b-it` | `gemma2:9b` | Gemma 2 (Google) | 9.2B |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `phi4-mini` | Phi-4 (Microsoft) | 3.8B |
| `ministral-8b` | `mistralai/Ministral-8B-Instruct-2410` | `ministral-3:8b` | Ministral (Mistral AI) | 8.0B |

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
  │  (seeded shuffle seed=42+q_id, majority vote at N=1,3,5,10,20)
  ▼
results/final/<model>_evaluation.csv & _evaluation_long.csv
  │  (10,000x bootstrap CIs, marginal gains, comparison figures)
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
   ollama pull ministral-3:8b
   ollama pull gemma2:9b

   python scripts/run_ollama.py --model qwen25-7b --workers 4
   python scripts/run_ollama.py --model phi4-mini --workers 4
   python scripts/run_ollama.py --model llama31-8b --workers 4
   python scripts/run_ollama.py --model ministral-8b --workers 4
   python scripts/run_ollama.py --model gemma2-9b --workers 1
   ```

#### Option B — Direct Hugging Face (`transformers` 4-bit or `vllm`)

Set `HF_TOKEN=hf_...` in `.env` (for gated models `llama31-8b`, `gemma2-9b`, `ministral-8b`), then run:
```powershell
python scripts/run_hf_local.py --all --batch-size 8 --quantization 4bit
# Or with vLLM on Linux/Colab:
python scripts/run_hf_local.py --all --backend vllm --batch-size 32
```

### 5. Evaluate & Generate Figures

```powershell
python scripts/evaluate.py --all-models
python scripts/analyze.py --all-models
```

All individual and multi-model CSVs, JSON summaries, PNG figures, and `reports/results_summary.md` will be regenerated deterministically from `results/raw/`.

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
│   ├── processed/gsm8k_test_200.csv   # Frozen 200-question GSM8K sample (seed=42)
│   └── metadata/dataset_metadata.json # Dataset sampling metadata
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
├── tests/                             # Unit & integration test suite (83 tests)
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
