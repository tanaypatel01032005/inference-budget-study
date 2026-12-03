# Inference-Time Computation vs. Reasoning Quality: How Many Sampled Generations Are Enough?

## Abstract

This study investigates how increasing inference-time computation—measured by the number of independent sampled generations $N$—improves mathematical reasoning accuracy under majority voting, and at what budget additional sampling hits diminishing returns. Using a frozen sample of 200 multi-step grade-school math word problems from the GSM8K `test` split (`seed=42`), we generate 20 independent completions per question across **five distinct open-weight model families** (`phi4-mini`, `qwen25-7b`, `gemma2-9b`, `llama31-8b`, and `ministral-8b`, totaling 20,000 completions) and evaluate exact-match accuracy across budgets $N \in \{1, 3, 5, 10, 20\}$. Our findings show that the onset of diminishing returns is strongly governed by a model's $N=1$ baseline accuracy: high-baseline models (>90% at $N=1$) saturate rapidly around $N=5$, mid-baseline `llama31-8b` (86.5%) uses $N=20$ compute to close the gap to 95.5%, and lower-baseline `ministral-8b` (50.0%) gains +27.0 percentage points by $N=20$ without saturating.

---

## 1. Introduction

Sampling multiple chain-of-thought solutions and selecting the consensus answer via majority voting (self-consistency) is a widely used test-time compute strategy for improving Large Language Model (LLM) reasoning. However, sampling $N$ completions multiplies inference compute and latency linearly with $N$. Determining where accuracy gains level off—and whether smaller or weaker models with larger $N$ can match stronger single-pass models—is essential for cost-effective deployment.

This study conducts a controlled, reproducible comparison across five independent model families on GSM8K using identical prompts, sampling parameters, parsing rules, and statistical evaluation.

---

## 2. Research Question

> How does increasing the number of independent generations affect the accuracy of language models on mathematical reasoning, and at what point do additional generations provide diminishing returns?

---

## 3. Hypothesis

Increasing the number of independent generations $N$ improves mathematical reasoning accuracy via majority voting, with the largest gains appearing at small budgets ($N=1 \rightarrow 5$) and marginal efficiency diminishing as $N$ grows. Moreover, models with lower $N=1$ accuracy have greater headroom to benefit from larger $N$ before plateauing.

---

## 4. Methodology

### 4.1 Dataset Selection

The study uses the official **GSM8K** (`main`, `test` split, 1,319 problems). Exactly **200 questions** are sampled without replacement using `random_seed: 42` and frozen in `data/processed/gsm8k_test_200.csv` with selection metadata recorded in `data/metadata/dataset_metadata.json`.

### 4.2 Models & Execution Infrastructure

Five instruction-tuned open-weight models spanning five independent model families were evaluated locally in 4-bit quantization (`Q4_K_M`) via Ollama (`scripts/run_ollama.py`) on an NVIDIA RTX 4060 (8 GB VRAM):

| Model Key | Family | Params | Reference Model | Parse Success (out of 4,000) |
|---|---|---:|---|---:|
| `phi4-mini` | Phi-4 (Microsoft) | 3.8B | `microsoft/Phi-4-mini-instruct` (`phi4-mini`) | 3,997 (99.9%) |
| `qwen25-7b` | Qwen 2.5 (Alibaba) | 7.6B | `Qwen/Qwen2.5-7B-Instruct` (`qwen2.5:7b`) | 3,999 (100.0%) |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | `google/gemma-2-9b-it` (`gemma2:9b`) | 3,996 (99.9%) |
| `llama31-8b` | Llama 3.1 (Meta) | 8.0B | `meta-llama/Llama-3.1-8B-Instruct` (`llama3.1:8b`) | 3,932 (98.3%) |
| `ministral-8b` | Ministral (Mistral AI) | 8.0B | `mistralai/Ministral-8B-Instruct-2410` (`ministral-3:8b`) | 3,996 (99.9%) |

### 4.3 Prompt Design

An identical zero-shot prompt template (`prompts/math_reasoning.txt`) is used across all 20,000 completions:

```text
Solve the following mathematical word problem carefully.

Show your reasoning clearly and then provide the final numerical answer.

At the very end of your response, output the final answer in exactly this format:

FINAL_ANSWER: <answer>

Problem:
{question}
```

No few-shot examples, hints, or budget-dependent instructions are included.

### 4.4 Generation Hyperparameters

- **Temperature**: `0.7`
- **Top-p**: `1.0`
- **Max tokens**: `1024` *(raised from `512` after pre-flight validation showed 1/25 truncation at 512 tokens)*
- **Seed**: `null` (independent stochastic completions)
- **Workload**: $200 \times 20 = 4,000$ completions per model (`20,000` total)

### 4.5 Evaluation & Voting Protocol

1. Raw completions (`results/raw/<model>_results.jsonl`) are parsed using a deterministic multi-method extractor (`FINAL_ANSWER:`, `FINAL ANSWER:`, `####`, `\boxed{}`) and normalized mathematically.
2. Each question's 20 completions are sorted by `generation_id` and deterministically shuffled using seed `42 + question_id`.
3. For each budget $N \in \{1, 3, 5, 10, 20\}$, the first $N$ completions are aggregated via plurality voting (deterministic earliest-occurrence tie-breaker).
4. Unparseable generations are excluded from candidate tallies while preserving the full 200-question denominator.

---

## 5. Metrics

- **Exact-Answer Accuracy**:
  $$\text{Accuracy}(N) = \frac{1}{200} \sum_{i=1}^{200} \mathbb{I}(\hat{y}_{i, N} = y_i^*)$$
- **Marginal Accuracy Gain**:
  $$\Delta(N_k) = \text{Accuracy}(N_k) - \text{Accuracy}(N_{k-1})$$
- **Gain per Additional Generation**:
  $$\text{Efficiency} = \frac{\Delta(N_k)}{N_k - N_{k-1}}$$
- **Confidence Intervals**: 95% non-parametric bootstrap intervals over 10,000 question-level resamples (`bootstrap_seed: 42`).

---

## 6. Results

### 6.1 Multi-Model Accuracy Summary (with 95% Bootstrap CIs)

| Model | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Total Gain ($1 \rightarrow 20$) |
|---|---:|---:|---:|---:|---:|---:|
| `phi4-mini` (3.8B) | **93.00%** `[89.5, 96.5]` | **95.00%** `[92.0, 98.0]` | 95.00% `[92.0, 97.5]` | **96.50%** `[94.0, 99.0]` | 95.50% `[92.5, 98.0]` | +2.50 pp |
| `qwen25-7b` (7.6B) | 90.50% `[86.5, 94.5]` | 94.00% `[90.5, 97.0]` | **96.00%** `[93.0, 98.5]` | 96.00% `[93.0, 98.5]` | **96.00%** `[93.0, 98.5]` | +5.50 pp |
| `gemma2-9b` (9.2B) | 91.50% `[87.5, 95.0]` | 93.00% `[89.0, 96.5]` | 94.00% `[90.5, 97.0]` | 93.50% `[90.0, 96.5]` | 93.50% `[90.0, 96.5]` | +2.00 pp |
| `llama31-8b` (8.0B) | 86.50% `[81.5, 91.0]` | 92.50% `[88.5, 96.0]` | 93.50% `[90.0, 96.5]` | 94.00% `[90.5, 97.0]` | 95.50% `[92.5, 98.0]` | +9.00 pp |
| `ministral-8b` (8.0B) | 50.00% `[43.0, 57.0]` | 56.50% `[49.5, 63.0]` | 65.00% `[58.5, 71.5]` | 70.50% `[64.0, 76.5]` | **77.00%** `[71.0, 82.5]` | **+27.00 pp** |

### 6.2 Marginal Accuracy Gains ($\Delta$ pp / Gain per Generation)

| Model | $1 \rightarrow 3$ (+2 gens) | $3 \rightarrow 5$ (+2 gens) | $5 \rightarrow 10$ (+5 gens) | $10 \rightarrow 20$ (+10 gens) |
|---|---:|---:|---:|---:|
| `phi4-mini` | +2.00 pp (`+0.0100/gen`) | 0.00 pp (`0.0000/gen`) | +1.50 pp (`+0.0030/gen`) | -1.00 pp (`-0.0010/gen`) |
| `qwen25-7b` | +3.50 pp (`+0.0175/gen`) | +2.00 pp (`+0.0100/gen`) | 0.00 pp (`0.0000/gen`) | 0.00 pp (`0.0000/gen`) |
| `gemma2-9b` | +1.50 pp (`+0.0075/gen`) | +1.00 pp (`+0.0050/gen`) | -0.50 pp (`-0.0010/gen`) | 0.00 pp (`0.0000/gen`) |
| `llama31-8b` | +6.00 pp (`+0.0300/gen`) | +1.00 pp (`+0.0050/gen`) | +0.50 pp (`+0.0010/gen`) | +1.50 pp (`+0.0015/gen`) |
| `ministral-8b` | +6.50 pp (`+0.0325/gen`) | +8.50 pp (`+0.0425/gen`) | +5.50 pp (`+0.0110/gen`) | +6.50 pp (`+0.0065/gen`) |

### 6.3 Visualizations

Generated by `scripts/analyze.py --all-models` in `results/analysis/figures/`:
1. `multi_model_comparison.png`: Scaling curves across all 5 models with 95% bootstrap confidence bands.
2. `multi_model_marginal_gain.png`: Grouped step-wise accuracy deltas ($\Delta$ pp) illustrating diminishing returns across transitions.
3. Per-model `<model>_accuracy_vs_generations.png`, `<model>_marginal_gain.png`, and `<model>_accuracy_vs_budget.png` plots.

---

## 7. Discussion

The empirical results reveal three distinct inference-scaling regimes rather than a single universal cutoff:

1. **Early Saturation in Strong Models ($N=5$ Sweet Spot):**
   `qwen25-7b`, `gemma2-9b`, and `phi4-mini` all start above 90% at $N=1$ and capture essentially all of their consensus gains by $N=5$ (`qwen25-7b` reaches its 96.0% ceiling at $N=5$; `gemma2-9b` peaks at 94.0% at $N=5$; `phi4-mini` hits 95.0% at $N=3$ and peaks at 96.5% at $N=10$). Scaling to $N=20$ yields zero improvement (or minor 1–2 question sampling variance of `-0.5` to `-1.0 pp`).
2. **Compute-Driven Catch-Up (`llama31-8b`):**
   Starting 4.0 to 6.5 pp behind the top models at $N=1$ (86.5%), `llama31-8b` realizes +6.0 pp immediately at $N=3$ (92.5%) and continues climbing to **95.5%** at $N=20$—matching `phi4-mini` (95.5%) and overtaking `gemma2-9b` (93.5%).
3. **Unsaturated Steep Scaling (`ministral-8b`):**
   Starting at 50.0% ($N=1$), `ministral-8b` gains **+27.0 pp** by $N=20$ (77.0%) and still gains +6.5 pp between $N=10$ and $N=20$, demonstrating that lower-accuracy models benefit substantially from budgets beyond $N=20$.
4. **Pretraining Quality vs. Parameter Count:**
   The 3.8B `phi4-mini` model outperforms the 9.2B `gemma2-9b` and 8.0B `ministral-8b` models at every tested budget, confirming that math-oriented training quality dominates raw parameter count—while majority voting can bridge modest gaps (e.g., `llama31-8b` at $N=20$ matching `phi4-mini`).

---

## 8. Limitations

1. **Benchmark Scope**: Evaluates GSM8K grade-school arithmetic only; harder competition math or formal proofs may saturate at larger $N$.
2. **Sample Size**: Evaluation uses 200 GSM8K test questions (`N=200`), meaning 1 question equals 0.50 percentage points and small fluctuations ($\pm 0.5$–$1.0\text{ pp}$) lie within bootstrap intervals.
3. **Quantization**: Models were evaluated in 4-bit `Q4_K_M` quantization on consumer hardware; full-precision weights could shift absolute baselines slightly.
4. **Outcome-Only Voting**: Plurality voting aggregates final extracted answers without verifying intermediate reasoning steps.

---

## 9. Conclusion

Increasing independent generations via majority voting substantially boosts mathematical reasoning accuracy, but **the point of diminishing returns depends directly on single-sample model strength**:
- For strong models ($\ge 90\%$ at $N=1$), **$N=5$ captures nearly all achievable gains** (`+2.5` to `+5.5 pp`), making larger budgets inefficient.
- For mid-tier models (~86% at $N=1$), scaling to **$N=10$–$20$** closes the performance gap with stronger models (`+9.0 pp`).
- For weaker models (~50% at $N=1$), inference-time scaling provides massive improvements (**+27.0 pp** at $N=20$) and remains unsaturated at $N=20$.

---

## 10. Reproducibility

Complete reproduction instructions, parameter settings, and isolated environment setup scripts are detailed in `README.md`.

---

## References

1. Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). Training Verifiers to Solve Math Word Problems. *arXiv:2110.14168*.
2. Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. *ICLR 2023*.
