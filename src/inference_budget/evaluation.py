"""Evaluation logic: parsing results, voting, and accuracy calculation."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from .config import load_config, resolve_path
from .parsing import extract_model_answer, normalize_answer, normalize_for_mode, answers_match
from .voting import evaluate_at_n


class IncompleteResultsError(ValueError):
    """Raised when evaluation results fail integrity or completeness checks."""
    pass


def parse_sheshnag_results(
    results_path: Path,
    config: Optional[Dict] = None,
) -> pd.DataFrame:
    """Parse raw Sheshnag JSONL results into a structured DataFrame.
    
    Args:
        results_path: Path to the raw results JSONL file.
        config: Configuration dictionary.
    
    Returns:
        DataFrame with parsed generations.
    """
    import re
    
    records = []
    
    with open(results_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                result = json.loads(line)
            except json.JSONDecodeError as e:
                records.append({
                    "question_id": -1,
                    "generation_id": -1,
                    "custom_id": "",
                    "request_ok": False,
                    "error": f"JSON decode error: {e}",
                    "raw_response": "",
                    "parsed_answer": None,
                    "answer_extraction_method": "unparseable",
                    "parse_success": False,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "total_tokens": None,
                })
                continue
            
            custom_id = result.get("custom_id", "")
            
            # Map only by custom_id (bad IDs -> question_id=-1)
            match = re.match(r'^[a-z0-9_]+_q(\d+)_g(\d+)$', custom_id) if custom_id else None
            if match:
                question_id = int(match.group(1))
                generation_id = int(match.group(2))
            else:
                question_id = -1
                generation_id = -1
            
            # Check for failure conditions (response null / error set / status != 200)
            error_val = result.get("error")
            response = result.get("response")
            
            request_ok = True
            error_text = None
            response_body = None
            
            if error_val is not None:
                request_ok = False
                error_text = json.dumps(error_val) if isinstance(error_val, (dict, list)) else str(error_val)
            elif response is None:
                request_ok = False
                error_text = "Response is null"
            elif isinstance(response, dict):
                status_code = response.get("status_code", 200)
                if status_code != 200:
                    request_ok = False
                    error_text = f"HTTP status {status_code}"
                else:
                    # Support both OpenAI wrapped (response.body) and Sheshnag flat (response) formats
                    response_body = response["body"] if "body" in response else response
                    if isinstance(response_body, dict) and response_body.get("error"):
                        request_ok = False
                        error_text = str(response_body.get("error"))
            
            raw_response = ""
            parsed_answer = None
            extraction_method = "unparseable"
            parse_success = False
            usage = {}
            
            answer_mode = (config or {}).get("dataset", {}).get("answer_mode", "numeric")
            if request_ok and isinstance(response_body, dict):
                choices = response_body.get("choices", [])
                if choices and isinstance(choices, list) and isinstance(choices[0], dict):
                    raw_response = choices[0].get("message", {}).get("content", "") or ""
                parsed_answer, extraction_method = extract_model_answer(raw_response, mode=answer_mode)
                parse_success = parsed_answer is not None
                usage = response_body.get("usage", {}) or {}
            
            record = {
                "question_id": question_id,
                "generation_id": generation_id,
                "custom_id": custom_id,
                "request_ok": request_ok,
                "error": error_text,
                "raw_response": raw_response,
                "parsed_answer": parsed_answer,
                "answer_extraction_method": extraction_method,
                "parse_success": parse_success,
                "prompt_tokens": usage.get("prompt_tokens") if usage else None,
                "completion_tokens": usage.get("completion_tokens") if usage else None,
                "total_tokens": usage.get("total_tokens") if usage else None,
            }
            records.append(record)
    
    df = pd.DataFrame(records)
    print(f"Parsed {len(df)} generation results")
    return df


def check_result_integrity(
    generations_df: pd.DataFrame,
    dataset_df: pd.DataFrame,
    config: Optional[Dict] = None,
    allow_incomplete: bool = False,
) -> None:
    """Validate completeness and integrity of generation results.
    
    Checks:
    - max(budgets) <= generations_per_question (always raises)
    - rows == questions * gens
    - no missing or short questions
    - no duplicate (question_id, generation_id)
    - no unexpected IDs (question_id == -1, or not in dataset, or generation_id not in 1..gens)
    - no failed requests (request_ok == False)
    
    Args:
        generations_df: DataFrame of parsed generations.
        dataset_df: DataFrame of dataset questions.
        config: Configuration dictionary.
        allow_incomplete: If True, warn instead of raising IncompleteResultsError.
    
    Raises:
        IncompleteResultsError: If integrity check fails and allow_incomplete is False,
            or if max(budgets) > generations_per_question.
    """
    if config is None:
        config = load_config()
    
    budgets = config["experiment"]["inference_budgets"]
    expected_gens = config["experiment"]["generations_per_question"]
    
    # Always raise if max(budgets) > generations_per_question
    if max(budgets) > expected_gens:
        raise IncompleteResultsError(
            f"Maximum inference budget ({max(budgets)}) exceeds "
            f"generations_per_question ({expected_gens})"
        )
    
    expected_questions = len(dataset_df)
    expected_total_rows = expected_questions * expected_gens
    dataset_qids = set(dataset_df["question_id"].unique())
    
    issues = []
    
    # 1. Total row count check
    if len(generations_df) != expected_total_rows:
        issues.append(
            f"Row count mismatch: expected {expected_total_rows} "
            f"({expected_questions} questions * {expected_gens} gens), got {len(generations_df)}"
        )
    
    # 2. Unexpected IDs (e.g. question_id == -1, or not in dataset_df, or generation_id not in 1..G)
    unexpected = generations_df[
        (~generations_df["question_id"].isin(dataset_qids)) |
        (generations_df["generation_id"] < 1) |
        (generations_df["generation_id"] > expected_gens)
    ]
    if len(unexpected) > 0:
        issues.append(
            f"Found {len(unexpected)} row(s) with unexpected or unparseable custom_ids"
        )
    
    # 3. Duplicate (question_id, generation_id)
    valid_id_rows = generations_df[generations_df["question_id"].isin(dataset_qids)]
    dupes = valid_id_rows.duplicated(subset=["question_id", "generation_id"]).sum()
    if dupes > 0:
        issues.append(f"Found {dupes} duplicate (question_id, generation_id) pairs")
    
    # 4. Missing or short questions
    gen_counts = generations_df.groupby("question_id").size()
    for q_id in dataset_qids:
        cnt = gen_counts.get(q_id, 0)
        if cnt < expected_gens:
            issues.append(
                f"Question {q_id} has {cnt} generations (expected {expected_gens})"
            )
            break
    
    # 5. Failed requests
    if "request_ok" in generations_df.columns:
        failed_count = (~generations_df["request_ok"]).sum()
        if failed_count > 0:
            issues.append(f"Found {failed_count} failed request(s)")
    
    if issues:
        msg = "Result integrity check failed:\n  - " + "\n  - ".join(issues)
        if not allow_incomplete:
            raise IncompleteResultsError(msg)
        else:
            print(f"WARNING: {msg}")


def run_evaluation(
    generations_df: pd.DataFrame,
    dataset_df: pd.DataFrame,
    config: Optional[Dict] = None,
    allow_incomplete: bool = False,
    n_orderings: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full evaluation across all inference budgets.

    For each question:
    1. Retrieve its generations and sort by generation_id BEFORE seeded shuffling,
       so results never depend on raw JSONL file order.
    2. Evaluate across ``n_orderings`` independent permutations (default from
       ``config['experiment']['n_orderings']``, or ``1`` if unset). When
       ``n_orderings > 1``, ``N=1`` uses exact expectation over all generations
       and ``N > 1`` averages correctness and vote counts across ``n_orderings``
       permutations, plus exact per-question token usage at each budget N.

    Args:
        generations_df: DataFrame with parsed generations.
        dataset_df: DataFrame with questions and gold answers.
        config: Configuration dictionary.
        allow_incomplete: If True, warn instead of raising error on incomplete results,
            and keep the full denominator (count missing questions as incorrect).
        n_orderings: Optional override for number of permutations per question.

    Returns:
        Tuple of (wide_results_df, long_results_df).
    """
    if config is None:
        config = load_config()

    check_result_integrity(
        generations_df, dataset_df, config, allow_incomplete=allow_incomplete
    )

    budgets = config["experiment"]["inference_budgets"]
    shuffle_seed = config["experiment"]["shuffle_seed"]
    answer_mode = config.get("dataset", {}).get("answer_mode", "numeric")
    effective_orderings = int(
        n_orderings if n_orderings is not None else config["experiment"].get("n_orderings", 1)
    )
    if effective_orderings < 1:
        raise ValueError(f"n_orderings must be >= 1, got {effective_orderings}")

    wide_records = []
    long_records = []

    def _num_series(df: pd.DataFrame, col: str) -> List[float]:
        if col not in df.columns or len(df) == 0:
            return [0.0] * len(df)
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).tolist()
        return [float(v) for v in vals]

    for _, q_row in dataset_df.iterrows():
        q_id = int(q_row["question_id"])
        gold = normalize_for_mode(str(q_row["gold_answer"]), mode=answer_mode)

        q_gens = generations_df[
            generations_df["question_id"] == q_id
        ].sort_values("generation_id").reset_index(drop=True)

        m_gens = len(q_gens)
        wide_record: Dict[str, Any] = {
            "question_id": q_id,
            "gold_answer": gold,
        }

        if m_gens == 0:
            for n in budgets:
                wide_record[f"answer_N{n}"] = None
                wide_record[f"correct_N{n}"] = False if effective_orderings == 1 else 0.0
                wide_record[f"valid_gens_N{n}"] = 0
                wide_record[f"votes_N{n}"] = 0
                long_records.append({
                    "question_id": q_id,
                    "N": n,
                    "predicted_answer": None,
                    "gold_answer": gold,
                    "correct": False if effective_orderings == 1 else 0.0,
                    "valid_generations": 0,
                    "total_votes": 0,
                    "unparseable": n,
                    "mean_prompt_tokens": 0.0,
                    "mean_completion_tokens": 0.0,
                    "mean_total_tokens": 0.0,
                })
            wide_records.append(wide_record)
            continue

        answers_base = q_gens["parsed_answer"].tolist()
        prompt_toks = _num_series(q_gens, "prompt_tokens")
        comp_toks = _num_series(q_gens, "completion_tokens")
        if "total_tokens" in q_gens.columns:
            total_toks = _num_series(q_gens, "total_tokens")
        else:
            total_toks = [p + c for p, c in zip(prompt_toks, comp_toks)]

        mean_prompt_per_gen = sum(prompt_toks) / m_gens
        mean_comp_per_gen = sum(comp_toks) / m_gens
        mean_total_per_gen = sum(total_toks) / m_gens

        rng = random.Random(shuffle_seed + q_id)
        base_indices = list(range(m_gens))

        # Generate deterministic permutations; perm_0 sets the representative predicted_answer.
        permutations: List[List[int]] = []
        for _ in range(effective_orderings):
            perm = list(base_indices)
            rng.shuffle(perm)
            permutations.append(perm)

        first_perm = permutations[0]
        first_answers = [answers_base[i] for i in first_perm]

        for n in budgets:
            eff_n = min(n, m_gens)
            rep_pred, rep_votes, rep_valid, _ = evaluate_at_n(first_answers, n)

            if effective_orderings == 1:
                prefix = first_perm[:eff_n]
                correct_val: Any = bool(answers_match(rep_pred, gold, mode=answer_mode))
                valid_val: Any = rep_valid
                votes_val: Any = rep_votes
                avg_prompt = float(sum(prompt_toks[i] for i in prefix))
                avg_comp = float(sum(comp_toks[i] for i in prefix))
                avg_total = float(sum(total_toks[i] for i in prefix))
            elif n == 1:
                # Exact pass@1 expectation across all m_gens completions (order-free).
                correct_val = sum(
                    1.0 for a in answers_base if answers_match(a, gold, mode=answer_mode)
                ) / m_gens
                valid_val = sum(1.0 for a in answers_base if a is not None) / m_gens
                votes_val = valid_val
                avg_prompt = mean_prompt_per_gen
                avg_comp = mean_comp_per_gen
                avg_total = mean_total_per_gen
            else:
                correct_sum = 0.0
                valid_sum = 0.0
                votes_sum = 0.0
                prompt_sum = 0.0
                comp_sum = 0.0
                total_sum = 0.0
                for perm in permutations:
                    perm_answers = [answers_base[i] for i in perm]
                    pred, v_cnt, v_valid, _ = evaluate_at_n(perm_answers, n)
                    if answers_match(pred, gold, mode=answer_mode):
                        correct_sum += 1.0
                    valid_sum += v_valid
                    votes_sum += v_cnt
                    prefix = perm[:eff_n]
                    prompt_sum += sum(prompt_toks[i] for i in prefix)
                    comp_sum += sum(comp_toks[i] for i in prefix)
                    total_sum += sum(total_toks[i] for i in prefix)

                correct_val = correct_sum / effective_orderings
                valid_val = valid_sum / effective_orderings
                votes_val = votes_sum / effective_orderings
                avg_prompt = prompt_sum / effective_orderings
                avg_comp = comp_sum / effective_orderings
                avg_total = total_sum / effective_orderings

            wide_record[f"answer_N{n}"] = rep_pred
            wide_record[f"correct_N{n}"] = correct_val
            wide_record[f"valid_gens_N{n}"] = valid_val
            wide_record[f"votes_N{n}"] = votes_val

            long_records.append({
                "question_id": q_id,
                "N": n,
                "predicted_answer": rep_pred,
                "gold_answer": gold,
                "correct": correct_val,
                "valid_generations": valid_val,
                "total_votes": votes_val,
                "unparseable": n - valid_val,
                "mean_prompt_tokens": avg_prompt,
                "mean_completion_tokens": avg_comp,
                "mean_total_tokens": avg_total,
            })

        wide_records.append(wide_record)

    wide_df = pd.DataFrame(wide_records)
    long_df = pd.DataFrame(long_records)

    return wide_df, long_df


def compute_accuracy(long_df: pd.DataFrame) -> pd.DataFrame:
    """Compute accuracy for each inference budget N.

    Args:
        long_df: Long-form evaluation results.

    Returns:
        DataFrame with accuracy per N.
    """
    summary = long_df.groupby("N").agg(
        total=("correct", "count"),
        correct=("correct", "sum"),
    ).reset_index()

    summary["accuracy"] = summary["correct"] / summary["total"]
    summary["incorrect"] = summary["total"] - summary["correct"]

    return summary[["N", "total", "correct", "incorrect", "accuracy"]]


def compute_token_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean prompt, completion, and total tokens per question at each N."""
    required = {"mean_prompt_tokens", "mean_completion_tokens", "mean_total_tokens"}
    if not required.issubset(long_df.columns):
        return pd.DataFrame(columns=[
            "N", "mean_prompt_tokens", "mean_completion_tokens", "mean_total_tokens"
        ])

    return (
        long_df.groupby("N", as_index=False)[
            ["mean_prompt_tokens", "mean_completion_tokens", "mean_total_tokens"]
        ]
        .mean()
        .sort_values("N")
        .reset_index(drop=True)
    )
