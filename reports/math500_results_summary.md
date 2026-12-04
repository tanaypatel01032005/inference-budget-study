# Multi-Model Results Summary

*Generated automatically by analyze.py --all-models*


## Accuracy and Token Cost by Model and Inference Budget

| Model | Family | Params | N | Accuracy | 95% CI Lower | 95% CI Upper | Mean Total Tokens/Q |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen25-7b | Qwen 2.5 (Alibaba) | 7.6B | 1 | 0.5320 | 0.4745 | 0.5895 | 753 |
| qwen25-7b | Qwen 2.5 (Alibaba) | 7.6B | 3 | 0.5628 | 0.5022 | 0.6236 | 2,259 |
| qwen25-7b | Qwen 2.5 (Alibaba) | 7.6B | 5 | 0.5867 | 0.5244 | 0.6495 | 3,761 |
| qwen25-7b | Qwen 2.5 (Alibaba) | 7.6B | 10 | 0.6056 | 0.5413 | 0.6695 | 7,523 |
| qwen25-7b | Qwen 2.5 (Alibaba) | 7.6B | 20 | 0.6164 | 0.5481 | 0.6830 | 15,054 |
| llama31-8b | Llama 3.1 (Meta) | 8.0B | 1 | 0.3870 | 0.3355 | 0.4390 | 792 |
| llama31-8b | Llama 3.1 (Meta) | 8.0B | 3 | 0.4383 | 0.3820 | 0.4942 | 2,372 |
| llama31-8b | Llama 3.1 (Meta) | 8.0B | 5 | 0.4813 | 0.4216 | 0.5402 | 3,964 |
| llama31-8b | Llama 3.1 (Meta) | 8.0B | 10 | 0.5285 | 0.4648 | 0.5901 | 7,926 |
| llama31-8b | Llama 3.1 (Meta) | 8.0B | 20 | 0.5494 | 0.4793 | 0.6172 | 15,834 |
| phi4-mini | Phi-4 (Microsoft) | 3.8B | 1 | 0.4828 | 0.4295 | 0.5345 | 609 |
| phi4-mini | Phi-4 (Microsoft) | 3.8B | 3 | 0.5365 | 0.4782 | 0.5927 | 1,826 |
| phi4-mini | Phi-4 (Microsoft) | 3.8B | 5 | 0.5821 | 0.5204 | 0.6411 | 3,042 |
| phi4-mini | Phi-4 (Microsoft) | 3.8B | 10 | 0.6179 | 0.5532 | 0.6799 | 6,085 |
| phi4-mini | Phi-4 (Microsoft) | 3.8B | 20 | 0.6230 | 0.5555 | 0.6879 | 12,173 |
| mistral-7b | Mistral (Mistral AI) | 7.2B | 1 | 0.0970 | 0.0730 | 0.1232 | 650 |
| mistral-7b | Mistral (Mistral AI) | 7.2B | 3 | 0.1087 | 0.0806 | 0.1395 | 1,952 |
| mistral-7b | Mistral (Mistral AI) | 7.2B | 5 | 0.1294 | 0.0958 | 0.1659 | 3,251 |
| mistral-7b | Mistral (Mistral AI) | 7.2B | 10 | 0.1555 | 0.1157 | 0.1987 | 6,503 |
| mistral-7b | Mistral (Mistral AI) | 7.2B | 20 | 0.1759 | 0.1268 | 0.2277 | 13,003 |

## Paired Marginal Accuracy Gains (Question-Aligned)

| Model | Transition | Delta (pp) | 95% Paired CI (pp) | Permutation p-value | Significant (p<0.05) |
|---|---|---:|---:|---:|---|
| qwen25-7b | 1->3 | +3.08 | [+2.34, +3.84] | 0.0001 | Yes |
| qwen25-7b | 3->5 | +2.39 | [+1.61, +3.26] | 0.0001 | Yes |
| qwen25-7b | 5->10 | +1.89 | [+0.98, +2.92] | 0.0001 | Yes |
| qwen25-7b | 10->20 | +1.08 | [-0.17, +2.40] | 0.1049 | No |
| llama31-8b | 1->3 | +5.13 | [+4.22, +6.07] | 0.0001 | Yes |
| llama31-8b | 3->5 | +4.30 | [+3.36, +5.25] | 0.0001 | Yes |
| llama31-8b | 5->10 | +4.72 | [+3.50, +5.98] | 0.0001 | Yes |
| llama31-8b | 10->20 | +2.09 | [+0.24, +4.04] | 0.0310 | Yes |
| phi4-mini | 1->3 | +5.38 | [+4.44, +6.33] | 0.0001 | Yes |
| phi4-mini | 3->5 | +4.55 | [+3.58, +5.61] | 0.0001 | Yes |
| phi4-mini | 5->10 | +3.58 | [+2.38, +4.86] | 0.0001 | Yes |
| phi4-mini | 10->20 | +0.51 | [-0.62, +1.61] | 0.3718 | No |
| mistral-7b | 1->3 | +1.17 | [+0.68, +1.70] | 0.0001 | Yes |
| mistral-7b | 3->5 | +2.07 | [+1.35, +2.86] | 0.0001 | Yes |
| mistral-7b | 5->10 | +2.60 | [+1.52, +3.80] | 0.0001 | Yes |
| mistral-7b | 10->20 | +2.04 | [+0.38, +3.81] | 0.0194 | Yes |

## Pairwise Model Comparisons (Paired Sign-Flip & Bootstrap Tests)

| N | Model A | Model B | Acc A | Acc B | Delta (A-B, pp) | 95% Paired CI (pp) | p-value | Significant |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | qwen25-7b | llama31-8b | 0.5320 | 0.3870 | +14.50 | [+9.40, +19.50] | 0.0001 | Yes |
| 1 | qwen25-7b | phi4-mini | 0.5320 | 0.4828 | +4.93 | [+1.03, +8.85] | 0.0164 | Yes |
| 1 | qwen25-7b | mistral-7b | 0.5320 | 0.0970 | +43.50 | [+38.15, +48.97] | 0.0001 | Yes |
| 1 | llama31-8b | phi4-mini | 0.3870 | 0.4828 | -9.57 | [-12.93, -6.28] | 0.0001 | Yes |
| 1 | llama31-8b | mistral-7b | 0.3870 | 0.0970 | +29.00 | [+24.60, +33.43] | 0.0001 | Yes |
| 1 | phi4-mini | mistral-7b | 0.4828 | 0.0970 | +38.58 | [+34.05, +43.17] | 0.0001 | Yes |
| 5 | qwen25-7b | llama31-8b | 0.5867 | 0.4813 | +10.54 | [+4.24, +16.77] | 0.0013 | Yes |
| 5 | qwen25-7b | phi4-mini | 0.5867 | 0.5821 | +0.46 | [-4.47, +5.40] | 0.8461 | No |
| 5 | qwen25-7b | mistral-7b | 0.5867 | 0.1294 | +45.73 | [+39.69, +51.89] | 0.0001 | Yes |
| 5 | llama31-8b | phi4-mini | 0.4813 | 0.5821 | -10.07 | [-14.53, -5.62] | 0.0001 | Yes |
| 5 | llama31-8b | mistral-7b | 0.4813 | 0.1294 | +35.19 | [+29.73, +40.72] | 0.0001 | Yes |
| 5 | phi4-mini | mistral-7b | 0.5821 | 0.1294 | +45.27 | [+39.65, +50.91] | 0.0001 | Yes |
| 20 | qwen25-7b | llama31-8b | 0.6164 | 0.5494 | +6.70 | [-0.81, +14.22] | 0.0850 | No |
| 20 | qwen25-7b | phi4-mini | 0.6164 | 0.6230 | -0.66 | [-6.84, +5.46] | 0.8287 | No |
| 20 | qwen25-7b | mistral-7b | 0.6164 | 0.1759 | +44.05 | [+36.88, +51.25] | 0.0001 | Yes |
| 20 | llama31-8b | phi4-mini | 0.5494 | 0.6230 | -7.36 | [-13.27, -1.58] | 0.0141 | Yes |
| 20 | llama31-8b | mistral-7b | 0.5494 | 0.1759 | +37.36 | [+30.22, +44.55] | 0.0001 | Yes |
| 20 | phi4-mini | mistral-7b | 0.6230 | 0.1759 | +44.71 | [+37.90, +51.54] | 0.0001 | Yes |
