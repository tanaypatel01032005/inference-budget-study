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
| `ministral-8b` | Ministral (Mistral AI) | 8.0B | `mistralai/Ministral-8B-Instruct-2410` | `ministral-3:8b` |
| `gemma2-9b` | Gemma 2 (Google) | 9.2B | `google/gemma-2-9b-it` | `gemma2:9b` |

## Experimental Procedure

1. **Generation phase**: Each of the 200 questions receives 20 independent completions per model using the fixed zero-shot prompt (`prompts/math_reasoning.txt`), `temperature: 0.7`, `top_p: 1.0`, `max_tokens: 1024`, and `seed: null`, producing 4,000 completions per model (20,000 total).
2. **Answer extraction**: The final numerical answer is extracted from each completion using a deterministic multi-method parser (`FINAL_ANSWER:`, `FINAL ANSWER:`, `####`, `\boxed{}`).
3. **Answer normalization**: Both model predictions and GSM8K gold answers (`#### <answer>`) are normalized (stripping markdown, `$` signs, commas, and trailing units) for exact mathematical comparison while preserving fraction vs. decimal distinctions (`1/2` vs `0.5`).
4. **Deterministic shuffling**: For each question, the 20 generations are sorted by `generation_id` and shuffled deterministically with seed `42 + question_id` to eliminate positional or delivery-order bias.
5. **Budget evaluation**: For each budget $N \in \{1, 3, 5, 10, 20\}$:
   - The prefix of $N$ responses from the shuffled sequence is selected.
   - Plurality/majority voting determines the predicted answer.
   - The prediction is compared against the normalized gold answer.

## Majority Voting Rule

- **Rule**: Plurality vote — the normalized answer with the highest frequency wins.
- **Tie-breaking**: Deterministic — on a tie, the candidate answer whose first occurrence appears earliest in the shuffled sequence is selected.
- **Unparseable responses**: Excluded from voting candidate counts while keeping the full 200-question denominator intact (questions with zero valid answers count as incorrect).

## Metrics

- **Primary**: Exact-answer accuracy $= \frac{\text{correct questions}}{200}$
- **Secondary**: Marginal improvement $\Delta(N_k) = \text{Accuracy}(N_k) - \text{Accuracy}(N_{k-1})$ and gain per generation $\frac{\Delta(N_k)}{N_k - N_{k-1}}$
- **Confidence**: 95% non-parametric bootstrap confidence intervals (10,000 question-level resamples, seed `42`)

## Key Design Principles

- The **question** is the experimental unit, not individual generations.
- Temperature is fixed at `0.7` with no per-generation seed so completions explore independent reasoning paths.
- Prompt template and sampling hyperparameters are held identical across all 5 models and all 20,000 requests.
- All budgets $N$ are derived from the single pool of 20 generations per question per model.
