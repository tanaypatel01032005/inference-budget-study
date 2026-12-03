# Inference Budget Study: How Many Sampled Generations Are Enough?

> **A controlled empirical study of inference-time computation vs. mathematical reasoning accuracy across 5 independent open-weight model families on GSM8K.**

---

## Abstract

Sampling multiple chain-of-thought solutions and selecting the consensus answer via majority voting (self-consistency) improves Large Language Model (LLM) reasoning accuracy, but multiplies inference cost linearly with the number of generations $N$. Using a frozen sample of **200 multi-step word problems** from the GSM8K `test` split (`seed=42`), we generate **20 independent completions per question** across **five distinct open-weight model families** (`phi4-mini`, `qwen25-7b`, `gemma2-9b`, `llama31-8b`, and `ministral-8b`, totaling **20,000 completions**) and evaluate exact-match accuracy across budgets $N \in \{1, 3, 5, 10, 20\}$. Our findings show that diminishing returns depend directly on a model's single-pass ($N=1$) accuracy: strong models ($\ge 90\%$ at $N=1$) saturate early around $N=5$, mid-baseline `llama31-8b` ($86.5\%$) closes the gap to $95.5\%$ by $N=20$, and lower-baseline `ministral-8b` ($50.0\%$) gains $+27.0$ percentage points by $N=20$ without saturating.

---

## Research Question & Hypothesis

> **Research Question:** How does increasing the number of independent generations ($N$) affect mathematical reasoning accuracy under majority voting, and at what point do additional generations provide diminishing returns?

**Hypothesis:** Increasing $N$ improves reasoning accuracy through majority voting, with the largest gains at small budgets ($N=1 \rightarrow 5$) and diminishing efficiency at larger $N$. Models with lower $N=1$ accuracy retain more headroom to scale before plateauing.

---

## Results Summary (200 Questions × 20 Generations × 5 Models)

### 1. Multi-Model Accuracy (with 95% Bootstrap CIs)

| Model | Family | Params | Parse Rate | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Total Gain ($1 \rightarrow 20$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `phi4-mini` | Phi-4 (Microsoft) | 3.8B | 99.9% | **93.00%** `[89.5, 96.5]` | **95.00%** `[92.0, 98.0]` | 95.00% `[92.0, 97.5]` | **96.50%** `[94.0, 99.0]` | 95.50% `[92.5, 98.0]` | +2.50 pp |
| `qwen25-7b` | Qwen 2.5 (Alibaba) | 7.6B | 100.0% | 90.50% `[86.5, 94.5]` | 94.00% `[90.5, 97.0]` | **96.00%** `[93.0, 98.5]` | 96.00% `[93.0, 98.5]` | **96.00%** `[93.0, 98.5]` | +5.50 pp |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | 99.9% | 91.50% `[87.5, 95.0]` | 93.00% `[89.0, 96.5]` | 94.00% `[90.5, 97.0]` | 93.50% `[90.0, 96.5]` | 93.50% `[90.0, 96.5]` | +2.00 pp |
| `llama31-8b` | Llama 3.1 (Meta) | 8.0B | 98.3% | 86.50% `[81.5, 91.0]` | 92.50% `[88.5, 96.0]` | 93.50% `[90.0, 96.5]` | 94.00% `[90.5, 97.0]` | 95.50% `[92.5, 98.0]` | +9.00 pp |
| `ministral-8b` | Ministral (Mistral AI) | 8.0B | 99.9% | 50.00% `[43.0, 57.0]` | 56.50% `[49.5, 63.0]` | 65.00% `[58.5, 71.5]` | 70.50% `[64.0, 76.5]` | **77.00%** `[71.0, 82.5]` | **+27.00 pp** |

### 2. Marginal Accuracy Gains ($\Delta$ pp / Gain per Additional Generation)

| Model | $1 \rightarrow 3$ (+2 gens) | $3 \rightarrow 5$ (+2 gens) | $5 \rightarrow 10$ (+5 gens) | $10 \rightarrow 20$ (+10 gens) |
|---|---:|---:|---:|---:|
| `phi4-mini` | +2.00 pp (`+0.0100/gen`) | 0.00 pp (`0.0000/gen`) | +1.50 pp (`+0.0030/gen`) | -1.00 pp (`-0.0010/gen`) |
| `qwen25-7b` | +3.50 pp (`+0.0175/gen`) | +2.00 pp (`+0.0100/gen`) | 0.00 pp (`0.0000/gen`) | 0.00 pp (`0.0000/gen`) |
| `gemma2-9b` | +1.50 pp (`+0.0075/gen`) | +1.00 pp (`+0.0050/gen`) | -0.50 pp (`-0.0010/gen`) | 0.00 pp (`0.0000/gen`) |
| `llama31-8b` | +6.00 pp (`+0.0300/gen`) | +1.00 pp (`+0.0050/gen`) | +0.50 pp (`+0.0010/gen`) | +1.50 pp (`+0.0015/gen`) |
| `ministral-8b` | +6.50 pp (`+0.0325/gen`) | +8.50 pp (`+0.0425/gen`) | +5.50 pp (`+0.0110/gen`) | +6.50 pp (`+0.0065/gen`) |

### 3. Visual Comparisons

![Multi-Model Comparison](results/analysis/figures/multi_model_comparison.png)

![Multi-Model Marginal Gain](results/analysis/figures/multi_model_marginal_gain.png)

Per-model curves, summary CSVs, and JSON outputs are stored in `results/analysis/`.

---

## Discussion & Key Findings

1. **Early Saturation in High-Baseline Models ($N=5$ Sweet Spot):**  
   `phi4-mini` (93.0% $\to$ 96.5% peak), `qwen25-7b` (90.5% $\to$ 96.0% plateau at $N=5$), and `gemma2-9b` (91.5% $\to$ 94.0% peak at $N=5$) capture nearly all consensus gains by **$N=5$**. Going to $N=10$ or $N=20$ multiplies compute 2×–4× for virtually zero extra accuracy.
2. **Compute-Driven Catch-Up (`llama31-8b`):**  
   Starting 4.0–6.5 pp behind the top models at $N=1$ (86.5%), `llama31-8b` gains +6.0 pp immediately at $N=3$ (92.5%) and reaches **95.5%** at $N=20$—matching `phi4-mini` (95.5%) and overtaking `gemma2-9b` (93.5%).
3. **Steep Unsaturated Scaling (`ministral-8b`):**  
   Starting at 50.0% ($N=1$), `ministral-8b` gains **+27.0 pp** by $N=20$ (77.0%) and still adds +6.5 pp between $N=10$ and $N=20$, proving that the diminishing-returns point shifts rightward for weaker models.
4. **Training Quality vs. Parameter Count:**  
   `phi4-mini` (3.8B) outperforms `gemma2-9b` (9.2B) and `ministral-8b` (8.0B) across every budget $N$, showing that domain-focused pretraining outweighs raw parameter count—while inference-time voting can close smaller baseline gaps.

---

## Experimental Design & Methodology

| Parameter | Specification |
|---|---|
| **Benchmark** | GSM8K (`main`, `test` split, 1,319 total questions) |
| **Sample** | `200` questions sampled without replacement (`random_seed: 42`) in [data/processed/gsm8k_test_200.csv](data/processed/gsm8k_test_200.csv) |
| **Generations / Question** | `20` independent completions per model (`20,000` total across 5 models) |
| **Evaluated Budgets ($N$)** | `[1, 3, 5, 10, 20]` from a single deterministically shuffled pool (`shuffle_seed: 42 + question_id`) |
| **Sampling Settings** | `temperature: 0.7`, `top_p: 1.0`, `max_tokens: 1024`, `seed: null` |
| **Prompt Template** | [prompts/math_reasoning.txt](prompts/math_reasoning.txt) (zero-shot step-by-step reasoning ending with `FINAL_ANSWER: <answer>`) |
| **Execution Runtime** | 4-bit `Q4_K_M` via Ollama on NVIDIA RTX 4060 (8 GB VRAM) |
| **Voting & Tie-Breaking** | Plurality vote over normalized answers; deterministic earliest-occurrence tie-breaker |
| **Metrics & Uncertainty** | Exact-match accuracy, marginal accuracy gain, and 95% bootstrap CIs (`10,000` question-level resamples, seed `42`) |

### Models Evaluated

| Config Name | Hugging Face Repo | Ollama Tag | Family | Params |
|---|---|---|---|---:|
| `qwen25-7b` | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5:7b` | Qwen 2.5 (Alibaba) | 7.6B |
| `llama31-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `llama3.1:8b` | Llama 3.1 (Meta) | 8.0B |
| `gemma2-9b` | `google/gemma-2-9b-it` | `gemma2:9b` | Gemma 2 (Google) | 9.2B |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `phi4-mini` | Phi-4 (Microsoft) | 3.8B |
| `ministral-8b` | `mistralai/Ministral-8B-Instruct-2410` | `ministral-3:8b` | Ministral (Mistral AI) | 8.0B |

---

## Limitations & Conclusion

- **Limitations:** (1) Evaluates GSM8K grade-school arithmetic only; (2) 200-question sample means 1 question = 0.50 pp, so minor $\pm 0.5$–$1.0\text{ pp}$ differences lie within bootstrap uncertainty; (3) models ran in 4-bit `Q4_K_M` quantization; (4) majority voting evaluates final extracted answers without step-level verification.
- **Conclusion:** There is no single universal optimal budget $N$. For strong models ($\ge 90\%$ at $N=1$), **$N=5$ captures nearly all achievable gains**; for mid-tier models (~86%), **$N=10$–$20$** bridges the gap to stronger models; and for lower-baseline models (~50%), sampling **$N \ge 20$** remains highly effective.

---

## Pipeline Overview

```text
GSM8K Test Split (1,319 questions)
  │  (random sample, seed=42)
  ▼
data/processed/gsm8k_test_200.csv (200 questions)
  │  (20 independent generations/question via Ollama or Hugging Face)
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
results/analysis/ (CSVs, JSON summaries, PNG charts)
```

---

## Reproducibility Guide

All caches (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `MPLCONFIGDIR`, temp files) are automatically pinned inside `.cache/` so nothing modifies global user directories.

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

### 2. Verify Installation Offline

```powershell
pytest -q
python scripts/run_mock.py --questions 20 --generations 50
```

### 3. Prepare Dataset

```powershell
python scripts/download_dataset.py --force
```

### 4. Generate Model Completions

#### Option A — Local GPU via Ollama (Recommended for 8 GB GPUs)
1. Start an isolated Ollama server in Terminal 1:
   ```powershell
   $env:OLLAMA_MODELS = "$PWD\.cache\ollama"
   $env:OLLAMA_NUM_PARALLEL = "4"
   ollama serve
   ```
2. Pull models and run in Terminal 2 (every run auto-resumes if interrupted; use `--workers 1` and `OLLAMA_NUM_PARALLEL=1` for `gemma2:9b` on 8 GB VRAM):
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
Set `HF_TOKEN=hf_...` in `.env`, then run:
```powershell
python scripts/run_hf_local.py --all --batch-size 8 --quantization 4bit
```

### 5. Evaluate & Regenerate Figures

```powershell
python scripts/evaluate.py --all-models
python scripts/analyze.py --all-models
```

---

## Repository Structure

```text
inference-budget-study/
├── README.md                          # Complete report, results, and reproducibility guide
├── requirements.txt                   # Core Python dependencies
├── pytest.ini                         # Pytest configuration (local temp dir)
├── .env.example                       # Environment template (HF_TOKEN)
├── config/config.yaml                 # Hyperparameters, seeds, models, and paths
├── prompts/math_reasoning.txt         # Fixed mathematical reasoning prompt template
├── data/
│   ├── processed/gsm8k_test_200.csv   # Frozen 200-question GSM8K sample (seed=42)
│   └── metadata/dataset_metadata.json # Dataset sampling metadata
├── src/inference_budget/
│   ├── config.py                      # Config, env loader, isolated cache setup
│   ├── dataset.py                     # GSM8K loader, sampler, gold parser
│   ├── prompting.py                   # Prompt template renderer
│   ├── parsing.py                     # Answer extraction and normalization
│   ├── voting.py                      # Deterministic plurality voter & tie-breaker
│   ├── evaluation.py                  # Integrity checks, seeded shuffle, multi-N eval
│   └── analysis.py                    # Bootstrap CIs, marginal gains, single/multi plots
├── scripts/
│   ├── setup_isolated_env.ps1         # Isolated Windows venv + CUDA setup
│   ├── setup_isolated_env.sh          # Isolated Linux/WSL venv setup
│   ├── download_dataset.py            # GSM8K sampler
│   ├── run_ollama.py                  # Concurrent resumable Ollama runner
│   ├── run_hf_local.py                # Resumable Hugging Face runner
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
    └── methodology.md                 # Formal experimental methodology
```

---

## References

1. Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). Training Verifiers to Solve Math Word Problems. *arXiv:2110.14168*.
2. Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. *ICLR 2023*.
