# Methodology

## Research Design

This study investigates how increasing the number of independent model generations ($N$) affects mathematical reasoning accuracy across **5 distinct open-weight LLM families** when answers are aggregated via majority voting.

## Dataset

- **Source**: GSM8K (Grade School Math 8K)
- **Split**: `test` (1,319 total problems)
- **Configuration**: `main`
- **Sample size**: 200 questions (`data/processed/gsm8k_test_200.csv`), randomly selected with `random_seed: 42`
- **Selection method**: Random sampling without replacement

## Models Evaluated

Five instruction-tuned models from five independent model families were evaluated locally in 4-bit quantization (`Q4_K_M`) via Ollama (`scripts/run_ollama.py`) on an NVIDIA RTX 4060 (8 GB VRAM):

| Config Name | Family | Params | Hugging Face Reference | Ollama Tag |
|---|---|---:|---|---|
| `phi4-mini` | Phi-4 (Microsoft) | 3.8B | `microsoft/Phi-4-mini-instruct` | `phi4-mini` |
| `qwen25-7b` | Qwen 2.5 (Alibaba) | 7.6B | `Qwen/Qwen2.5-7B-Instruct` | `qwen2.5:7b` |
| `llama31-8b` | Llama 3.1 (Meta) | 8.0B | `meta-llama/Llama-3.1-8B-Instruct` | `llama3.1:8b` |
| `mistral-7b` | Mistral (Mistral AI) | 7.2B | `mistralai/Mistral-7B-Instruct-v0.3` | `mistral` |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | `google/gemma-2-9b-it` | `gemma2:9b` |

*(Confirmed from raw JSONL metadata: all 4,000 Mistral completions recorded `"model": "mistral"`, i.e., Ollama `mistral:latest` / Mistral-7B-Instruct-v0.3; `qwen25-7b` questions 1–5 recorded `"Qwen/Qwen2.5-7B-Instruct"` and questions 6–200 recorded `"qwen2.5:7b"`.)*

## Experimental Procedure

1. **Generation phase**: Each of the 200 questions receives 20 independent completions per model using the fixed zero-shot prompt (`prompts/math_reasoning.txt`), `temperature: 0.7`, `top_p: 1.0`, `max_tokens: 1024`, and `seed: null`, producing 4,000 completions per model (20,000 total).
2. **Answer extraction**: The final numerical answer is extracted from each completion using a deterministic multi-method parser (`FINAL_ANSWER:`, `FINAL ANSWER:`, `####`, `\boxed{}`).
3. **Answer normalization**: Both model predictions and GSM8K gold answers (`#### <answer>`) are normalized (stripping markdown, `$` signs, commas, and trailing units) for exact mathematical comparison while preserving fraction vs. decimal distinctions (`1/2` vs `0.5`).
4. **Ordering averaging (`n_orderings: 200`)**: For each question, the 20 generations are sorted by `generation_id` and shuffled deterministically across `200` permutations seeded from `42 + question_id`. At $N=1$, exact expectation over all 20 completions is computed; for $N \in \{3, 5, 10, 20\}$, correctness and cumulative token counts are averaged across all 200 orderings.
5. **Budget & token evaluation**: For each ordering and budget $N \in \{1, 3, 5, 10, 20\}$:
   - The prefix of $N$ responses determines the plurality/majority vote outcome and cumulative token cost (`prompt_tokens + completion_tokens`).
   - Mean per-question correctness across orderings is recorded alongside mean prompt, completion, and total tokens.

## Majority Voting Rule

- **Rule**: Plurality vote — the normalized answer with the highest frequency wins.
- **Tie-breaking**: Deterministic — on a tie, the candidate answer whose first occurrence appears earliest in the shuffled sequence is selected.
- **Unparseable responses**: Excluded from voting candidate counts while keeping the full 200-question denominator intact (questions with zero valid answers count as incorrect).

## Metrics

- **Primary**: Ordering-averaged exact-answer accuracy $= \frac{1}{200}\sum_{i=1}^{200} \bar{s}_{i,N}$
- **Secondary**: Marginal improvement $\Delta(N_k) = \text{Accuracy}(N_k) - \text{Accuracy}(N_{k-1})$, gain per generation $\frac{\Delta(N_k)}{N_k - N_{k-1}}$, and mean total tokens per question
- **Confidence & Paired Hypothesis Testing**:
  - 95% non-parametric bootstrap CIs (`10,000` question-level resamples, `bootstrap_seed: 42`)
  - Within-model paired marginal difference tests (`95%` paired bootstrap CIs and two-sided paired sign-flip permutation p-values, `10,000` permutations)
  - Pairwise between-model paired comparisons on the same 200 questions at $N \in \{1, 5, 20\}$

## Key Design Principles

- The **question** is the experimental unit, not individual generations.
- Temperature is fixed at `0.7` with no per-generation seed so completions explore independent reasoning paths.
- Prompt template and sampling hyperparameters are held identical across all 5 models and all 20,000 requests.
- All budgets $N$ are derived from the single pool of 20 generations per question per model.
