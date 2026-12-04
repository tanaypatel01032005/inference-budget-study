# Inference-Time Computation vs. Reasoning Quality: How Many Sampled Generations Are Enough?

## Abstract

This study investigates how increasing inference-time computation—measured by both the number of independent sampled generations ($N$) and total generated tokens—improves mathematical reasoning accuracy under majority voting, and at what budget additional sampling hits diminishing returns. Using a frozen sample of 200 multi-step grade-school math word problems from the GSM8K `test` split (`seed=42`), we generate 20 independent completions per question across **five distinct open-weight model families** (`qwen25-7b`, `phi4-mini`, `gemma2-9b`, `llama31-8b`, and `mistral-7b`, totaling 20,000 completions), average outcomes over **200 completion orderings** (exact $N=1$ expectation), and apply **question-aligned paired bootstrap and permutation tests** across budgets $N \in \{1, 3, 5, 10, 20\}$. Removing single-ordering variance alters the baseline conclusions: `qwen25-7b` leads at every budget (`93.72%` at $N=1$ to `96.26%` at $N=20$), `gemma2-9b` (`92.37%`) saturates earliest by $N=3$, `qwen25-7b`, `phi4-mini` (`91.38% -> 95.50%`), and `llama31-8b` (`86.75% -> 95.50%`) obtain statistically significant gains through $N=10$ before plateauing at $N=20$, and `mistral-7b` (`51.22% -> 77.20%`) climbs +25.97 pp without saturating. By $N=20$, pairwise differences among the top four models are statistically indistinguishable ($p \ge 0.1476$).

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
| `qwen25-7b` | Qwen 2.5 (Alibaba) | 7.6B | `Qwen/Qwen2.5-7B-Instruct` (`qwen2.5:7b`) | 3,999 (100.0%) |
| `phi4-mini` | Phi-4 (Microsoft) | 3.8B | `microsoft/Phi-4-mini-instruct` (`phi4-mini`) | 3,997 (99.9%) |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | `google/gemma-2-9b-it` (`gemma2:9b`) | 3,996 (99.9%) |
| `llama31-8b` | Llama 3.1 (Meta) | 8.0B | `meta-llama/Llama-3.1-8B-Instruct` (`llama3.1:8b`) | 3,932 (98.3%) |
| `mistral-7b` | Mistral (Mistral AI) | 7.2B | `mistralai/Mistral-7B-Instruct-v0.3` (`mistral`) | 3,996 (99.9%) |

*Model verification note:* Inspecting raw JSONL response metadata confirmed all 4,000 completions in the Mistral run recorded `"model": "mistral"` (Ollama `mistral:latest` / Mistral-7B-Instruct-v0.3, 7.2B) rather than `Ministral-8B-Instruct-2410`; the label was corrected to `mistral-7b` throughout. In `qwen25-7b_results.jsonl`, questions 1–5 (`100` completions) recorded `"Qwen/Qwen2.5-7B-Instruct"` while questions 6–200 (`3,900` completions) recorded `"qwen2.5:7b"`.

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
2. Each question's 20 completions are sorted by `generation_id` and shuffled across `200` permutations seeded from `42 + question_id`.
3. For $N=1$, exact expectation over all 20 completions is computed; for $N \in \{3, 5, 10, 20\}$, plurality voting (deterministic earliest-occurrence tie-breaker) and cumulative token usage (`prompt_tokens + completion_tokens`) are averaged across the 200 permutations.
4. Unparseable generations are excluded from candidate tallies while preserving the full 200-question denominator.

---

## 5. Metrics

- **Ordering-Averaged Exact-Answer Accuracy**:
  $$\text{Accuracy}(N) = \frac{1}{200} \sum_{i=1}^{200} \bar{s}_{i, N}$$
- **Marginal Accuracy Gain**:
  $$\Delta(N_k) = \text{Accuracy}(N_k) - \text{Accuracy}(N_{k-1})$$
- **Gain per Additional Generation & Token Cost**:
  $$\text{Efficiency} = \frac{\Delta(N_k)}{N_k - N_{k-1}}, \qquad \text{Mean Tokens/Q}(N) = \frac{1}{200}\sum_{i=1}^{200} \bar{T}_{i, N}$$
- **Paired Statistical Inference**:
  - 95% non-parametric bootstrap confidence intervals (`10,000` question-level resamples, `bootstrap_seed: 42`) for both marginal levels and question-aligned differences $d_i$.
  - Two-sided paired sign-flip permutation tests (`10,000` random sign-flips across $d_i$) for consecutive budget transitions (`N_k -> N_{k+1}`), total scaling (`1 -> 20`), and pairwise model comparisons at $N \in \{1, 5, 20\}$.

---

## 6. Results

### 6.1 Multi-Model Accuracy Summary (with 95% Bootstrap CIs & Paired `1 -> 20` Gains)

| Model | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Total Gain ($1 \rightarrow 20$) |
|---|---:|---:|---:|---:|---:|---:|
| `qwen25-7b` (7.6B) | **93.72%** `[91.0, 96.1]` | **95.25%** `[92.5, 97.6]` | **95.82%** `[93.0, 98.1]` | **96.18%** `[93.4, 98.5]` | **96.26%** `[93.5, 98.5]` | +2.53 pp `[+1.55, +3.60]`, $p=0.0001$ |
| `phi4-mini` (3.8B) | 91.38% `[88.8, 93.7]` | 94.14% `[91.6, 96.4]` | 95.29% `[92.7, 97.5]` | 95.87% `[93.1, 98.2]` | 95.50% `[92.5, 98.0]` | +4.12 pp `[+2.35, +5.90]`, $p=0.0001$ |
| `llama31-8b` (8.0B) | 86.75% `[83.5, 89.7]` | 91.09% `[88.0, 94.0]` | 93.21% `[90.2, 95.9]` | 94.71% `[91.8, 97.3]` | 95.50% `[92.5, 98.0]` | +8.75 pp `[+6.48, +11.15]`, $p=0.0001$ |
| `gemma2-9b` (9.2B) | 92.37% `[89.0, 95.3]` | 93.20% `[89.7, 96.2]` | 93.48% `[90.0, 96.5]` | 93.46% `[89.8, 96.6]` | 93.50% `[90.0, 96.5]` | +1.13 pp `[+0.05, +2.23]`, $p=0.0522$ |
| `mistral-7b` (7.2B) | 51.22% `[46.9, 55.5]` | 58.75% `[53.8, 63.6]` | 66.67% `[61.5, 71.7]` | 73.34% `[68.1, 78.4]` | **77.20%** `[71.4, 82.7]` | **+25.97 pp** `[+22.09, +29.91]`, $p=0.0001$ |

### 6.2 Paired Marginal Accuracy Gains ($\Delta$ pp / Paired $p$-value)

| Model | $1 \rightarrow 3$ | $3 \rightarrow 5$ | $5 \rightarrow 10$ | $10 \rightarrow 20$ |
|---|---:|---:|---:|---:|
| `qwen25-7b` | +1.52 pp ($p=0.0001$) | +0.57 pp ($p=0.0001$) | +0.36 pp ($p=0.0112$) | +0.08 pp ($p=0.4104$, ns) |
| `phi4-mini` | +2.77 pp ($p=0.0001$) | +1.15 pp ($p=0.0001$) | +0.57 pp ($p=0.0136$) | -0.36 pp ($p=0.2078$, ns) |
| `llama31-8b` | +4.34 pp ($p=0.0001$) | +2.12 pp ($p=0.0001$) | +1.50 pp ($p=0.0001$) | +0.79 pp ($p=0.1153$, ns) |
| `gemma2-9b` | +0.83 pp ($p=0.0002$) | +0.28 pp ($p=0.0975$, ns) | -0.02 pp ($p=0.8763$, ns) | +0.04 pp ($p=0.8978$, ns) |
| `mistral-7b` | +7.52 pp ($p=0.0001$) | +7.92 pp ($p=0.0001$) | +6.68 pp ($p=0.0001$) | +3.86 pp ($p=0.0003$) |

### 6.3 Token Compute Cost (Mean Total Tokens per Question)

| Model | Mean Prompt | Mean Completion | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma2-9b` | 120 | 168 | 288 | 862 | 1,437 | 2,875 | 5,751 |
| `phi4-mini` | 107 | 218 | 325 | 976 | 1,627 | 3,253 | 6,507 |
| `llama31-8b` | 115 | 230 | 345 | 1,034 | 1,725 | 3,449 | 6,899 |
| `mistral-7b` | 129 | 262 | 391 | 1,174 | 1,956 | 3,912 | 7,824 |
| `qwen25-7b` | 137 | 289 | 426 | 1,277 | 2,129 | 4,257 | 8,515 |

### 6.4 Visualizations

Generated by `scripts/analyze.py --all-models` in `results/analysis/figures/`:
1. `multi_model_comparison.png`: Ordering-averaged scaling curves across all 5 models with 95% bootstrap confidence bands.
2. `multi_model_accuracy_vs_tokens.png`: Accuracy vs. cumulative token compute per question across model families.
3. `multi_model_marginal_gain.png`: Grouped step-wise accuracy deltas ($\Delta$ pp) by model and transition.
4. Per-model `<model>_accuracy_vs_generations.png`, `<model>_marginal_gain.png`, and `<model>_accuracy_vs_budget.png` plots.

### 6.5 Harder Benchmark Extension: `MATH-500` (4 Models, 16,000 Completions)

To test behavior away from GSM8K's 93%–96% ceiling, we evaluated 200 level-stratified `HuggingFaceH4/MATH-500` problems (`max_tokens: 2048`, LaTeX/rational equivalence matching, 200 orderings) across `qwen25-7b`, `phi4-mini`, `llama31-8b`, and `mistral-7b` (`gemma2-9b` omitted):

| Model | $N=1$ | $N=3$ | $N=5$ | $N=10$ | $N=20$ | Gain ($1 \to 20$) & Paired $p$ | Mean Tokens ($N=20$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `phi4-mini` (3.8B) | 48.28% | 53.65% | 58.21% | **61.79%** | **62.30%** | **+14.03 pp** `[+10.84, +17.38]`, $p=0.0001$ | 12,173 |
| `qwen25-7b` (7.6B) | **53.20%** | **56.28%** | **58.67%** | 60.56% | 61.64% | +8.44 pp `[+5.59, +11.52]`, $p=0.0001$ | 15,054 |
| `llama31-8b` (8.0B) | 38.70% | 43.83% | 48.13% | 52.85% | 54.94% | **+16.24 pp** `[+12.46, +20.02]`, $p=0.0001$ | 15,834 |
| `mistral-7b` (7.2B) | 9.70% | 10.87% | 12.94% | 15.55% | 17.59% | +7.89 pp `[+4.71, +11.35]`, $p=0.0001$ | 13,003 |

- **Crossover & token efficiency:** At $N=1$, `qwen25-7b` leads `phi4-mini` (`+4.93 pp`, $p=0.0164$), yet `phi4-mini` catches up by $N=5$ ($p=0.8461$) and overtakes by $N=10$–$20$ (`62.30%` vs `61.64%`) with **19.1% fewer tokens** (`12,173` vs `15,054`).
- **Right-shifted saturation:** While `qwen25-7b` and `phi4-mini` level off after $N=10$ ($10 \to 20$ $p=0.1049$ and $0.3718$), `llama31-8b` (`+2.09 pp`, $p=0.0310$) and `mistral-7b` (`+2.04 pp`, $p=0.0194$) continue obtaining significant gains through $N=20$.
- **Difficulty tiers (Levels 1–5):** Gains peak on intermediate-to-hard Levels 2–3 (`+19.2` to `+25.7 pp` for `phi4-mini`/`llama31-8b`) and taper at Level 5 (`+3.3` to `+10.1 pp`). On `llama31-8b`, 423 completions (`10.6%`) hit the 2,048-token cap (`finish_reason="length"`), yet consensus still raised accuracy by `+16.24 pp`.

---

## 7. Discussion

Averaging across 200 permutations and applying paired statistical tests revises several naive conclusions from single-permutation evaluation:

1. **`qwen25-7b` Leads Across Every Budget (Correcting Single-Shuffle Noise):**
   Under a single arbitrary ordering (`seed=42`), `phi4-mini` appeared ahead at $N=1$ (`93.0%` vs `90.5%` for `qwen25-7b`). When averaged over all 20 completions per question, **`qwen25-7b` leads every model at every budget** (`93.72%` $\to$ `96.26%`), and `gemma2-9b` (`92.37%`) slightly edges `phi4-mini` (`91.38%`) at $N=1$ (though `+1.00 pp`, $p=0.4385$ is not significant).
2. **Paired Significance Separates Real Gains from Noise:**
   - `gemma2-9b` saturates earliest at **$N=3$** (`3->5`: `+0.28 pp`, $p=0.0975$).
   - `qwen25-7b`, `phi4-mini`, and `llama31-8b` continue obtaining statistically significant gains through **$N=10$** (`5->10`: $p=0.0112$, $0.0136$, and $0.0001$), then plateau from $N=10 \rightarrow 20$ ($p=0.4104$, $0.2078$, and $0.1153$). In particular, `phi4-mini`'s apparent `-0.36 pp` dip at $N=20$ is statistically non-significant.
3. **Majority Voting Bridges Baseline Deficits & Reveals Statistical Parity Among Top Models:**
   At $N=1$, `llama31-8b` (`86.75%`) significantly trails `qwen25-7b` (`-6.98 pp`, $p=0.0001$), `gemma2-9b` (`-5.63 pp`, $p=0.0002$), and `phi4-mini` (`-4.62 pp`, $p=0.0003$). By $N=20$ (`95.50%`), pairwise tests among `qwen25-7b`, `phi4-mini`, `llama31-8b`, and `gemma2-9b` show no statistically significant differences ($p \ge 0.1476$). Thus 3.8B `phi4-mini` matches 7.6B–9.2B peers at half the parameter count, while `mistral-7b` (`51.22% -> 77.20%`) still climbs significantly at $N=10 \to 20$ ($+3.86\text{ pp}$, $p=0.0003$).
4. **Accuracy per Token:**
   `qwen25-7b` uses ~48% more tokens per generation (`426`) than `gemma2-9b` (`288`), yet still dominates token-efficiency at higher accuracy targets: `qwen25-7b` at $N=3$ (`1,277` tok/Q, `95.25%`) and `phi4-mini` at $N=5$ (`1,627` tok/Q, `95.29%`) match `llama31-8b` at $N=20$ (`6,899` tok/Q, `95.50%`) using **4.2×–5.4× fewer tokens**.

---

## 8. Limitations

1. **Benchmark Scope**: Evaluates GSM8K grade-school arithmetic only; harder competition math or formal proofs may saturate at larger $N$.
2. **Sample Size**: Evaluation uses 200 GSM8K test questions (`N=200`), meaning 1 question equals 0.50 percentage points and small fluctuations ($\pm 0.5$–$1.0\text{ pp}$) lie within bootstrap intervals.
3. **Quantization**: Models were evaluated in 4-bit `Q4_K_M` quantization on consumer hardware; full-precision weights could shift absolute baselines slightly.
4. **Outcome-Only Voting**: Plurality voting aggregates final extracted answers without verifying intermediate reasoning steps.

---

## 9. Conclusion

Increasing independent generations via majority voting substantially boosts mathematical reasoning accuracy, with **statistically verified diminishing returns governed by baseline strength**:
- For **`gemma2-9b`** (`92.37%` at $N=1$), **$N=3$** already captures its reliable gain (`+0.83 pp`, $p=0.0002$), with no significant gains thereafter ($p \ge 0.0975$).
- For **`qwen25-7b`** (`93.72%`), **`phi4-mini`** (`91.38%`), and **`llama31-8b`** (`86.75%`), gains remain statistically significant through **$N=10$** before plateauing from $N=10 \rightarrow 20$ ($p \ge 0.1153$), leaving all top four models statistically tied by $N=20$ ($93.50\%$–$96.26\%$).
- For **`mistral-7b`** (`51.22%` at $N=1$), inference-time scaling delivers massive, statistically significant gains across every step (**+25.97 pp** at $N=20$, $p=0.0001$) and remains unsaturated at $N=20$.

---

## 10. Reproducibility

Complete reproduction instructions, parameter settings, and isolated environment setup scripts are detailed in `README.md`.

---

## References

1. Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., & Schulman, J. (2021). Training Verifiers to Solve Math Word Problems. *arXiv:2110.14168*.
2. Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. *ICLR 2023*.
