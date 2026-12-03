"""Tests for multi-model config, HF runner formatting/resume helpers, and comparison plots."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_hf_local import (
    build_pending_items,
    format_result_record,
    load_completed_ids,
    resolve_models,
)
from scripts.run_ollama import resolve_ollama_tag, verify_ollama_gpu
from src.inference_budget.analysis import (
    compute_marginal_gains,
    compute_paired_marginal_gains,
    compute_paired_model_comparisons,
    create_multi_model_accuracy_vs_tokens_plot,
    create_multi_model_comparison_plot,
    create_multi_model_marginal_gain_plot,
    paired_comparison_test,
)
from src.inference_budget.config import apply_benchmark_config, configure_isolated_caches, load_config
from src.inference_budget.dataset import select_math500_questions
from src.inference_budget.evaluation import (
    compute_accuracy,
    compute_token_summary,
    parse_sheshnag_results,
    run_evaluation,
)
from src.inference_budget.parsing import answers_match, extract_model_answer, normalize_math_answer


class TestHFRunnerHelpers:
    """Tests for Hugging Face local runner helpers and resume behavior."""

    def test_config_defines_five_distinct_models(self):
        config = load_config()
        assert config["experiment"]["n_orderings"] == 200
        models = config.get("models", [])
        assert len(models) == 5
        names = [m["name"] for m in models]
        repos = [m["repo_id"] for m in models]
        assert len(set(names)) == 5
        assert len(set(repos)) == 5
        assert "mistral-7b" in names
        mistral_entry = next(m for m in models if m["name"] == "mistral-7b")
        assert mistral_entry["ollama_tag"] == "mistral"
        assert mistral_entry["repo_id"] == "mistralai/Mistral-7B-Instruct-v0.3"
        ollama_tags = [resolve_ollama_tag(m) for m in models]
        assert len(set(ollama_tags)) == 5

    def test_resolve_models(self):
        config = load_config()
        all_models = resolve_models(config, model_arg=None, run_all=True)
        assert len(all_models) == 5

        single = resolve_models(config, model_arg="qwen25-7b", run_all=False)
        assert len(single) == 1
        assert single[0]["repo_id"] == "Qwen/Qwen2.5-7B-Instruct"

        phi = resolve_models(config, model_arg="phi4-mini", run_all=False)
        assert phi[0]["repo_id"] == "microsoft/Phi-4-mini-instruct"
        assert phi[0].get("trust_remote_code") is True

        custom = resolve_models(config, model_arg="some-org/Custom-Model-7B", run_all=False)
        assert custom[0]["name"] == "custom-model-7b"
        assert custom[0]["repo_id"] == "some-org/Custom-Model-7B"

    def test_configure_isolated_caches(self, tmp_path, monkeypatch):
        import os
        for key in ("HF_HOME", "HF_HUB_CACHE", "TORCH_HOME", "PIP_CACHE_DIR"):
            monkeypatch.delenv(key, raising=False)
        root = configure_isolated_caches(cache_root=tmp_path / ".cache")
        assert root.is_dir()
        assert Path(os.environ["HF_HOME"]) == root / "huggingface"
        assert Path(os.environ["TORCH_HOME"]) == root / "torch"
        assert Path(os.environ["PIP_CACHE_DIR"]) == root / "pip"

    def test_resume_skips_completed_ids_and_parses_cleanly(self, tmp_path):
        out_path = tmp_path / "qwen_results.jsonl"
        rec = format_result_record(
            custom_id="gsm8k_q000001_g0001",
            model_id="Qwen/Qwen2.5-7B-Instruct",
            content="Step 1...\nFINAL_ANSWER: 42",
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=25,
        )
        out_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")

        completed = load_completed_ids(out_path)
        assert completed == {"gsm8k_q000001_g0001"}

        df = pd.DataFrame([{"question_id": 1, "question": "What is 21*2?"}])
        pending = build_pending_items(df, "Problem:\n{question}", n_generations=3, completed_ids=completed)
        assert [cid for cid, _ in pending] == ["gsm8k_q000001_g0002", "gsm8k_q000001_g0003"]

        parsed = parse_sheshnag_results(out_path)
        assert len(parsed) == 1
        assert bool(parsed.loc[0, "request_ok"]) is True
        assert parsed.loc[0, "parsed_answer"] == "42"
        assert parsed.loc[0, "completion_tokens"] == 25


class TestMultiModelPlots:
    """Tests for multi-model comparison plots."""

    def test_multi_model_plots_generated(self, tmp_path):
        s1 = pd.DataFrame({
            "N": [1, 3, 5],
            "accuracy": [0.70, 0.78, 0.82],
            "total": [200, 200, 200],
            "mean_total_tokens": [300.0, 900.0, 1500.0],
        })
        s2 = pd.DataFrame({
            "N": [1, 3, 5],
            "accuracy": [0.75, 0.83, 0.86],
            "total": [200, 200, 200],
            "mean_total_tokens": [250.0, 750.0, 1250.0],
        })
        ci1 = {1: (0.70, 0.64, 0.76), 3: (0.78, 0.72, 0.84), 5: (0.82, 0.76, 0.87)}
        ci2 = {1: (0.75, 0.69, 0.81), 3: (0.83, 0.78, 0.88), 5: (0.86, 0.81, 0.91)}

        p1 = create_multi_model_comparison_plot(
            {"qwen25-7b (7.6B)": (s1, ci1), "llama31-8b (8.0B)": (s2, ci2)},
            output_path=tmp_path / "comp.png",
        )
        p2 = create_multi_model_marginal_gain_plot(
            {"qwen25-7b": compute_marginal_gains(s1), "llama31-8b": compute_marginal_gains(s2)},
            output_path=tmp_path / "gains.png",
        )
        p3 = create_multi_model_accuracy_vs_tokens_plot(
            {"qwen25-7b (7.6B)": (s1, ci1), "llama31-8b (8.0B)": (s2, ci2)},
            output_path=tmp_path / "tokens.png",
        )
        assert p1.exists() and p1.stat().st_size > 0
        assert p2.exists() and p2.stat().st_size > 0
        assert p3.exists() and p3.stat().st_size > 0


class TestMultiOrderingAndPairedStats:
    """Tests for ordering-averaged evaluation, token summary, and paired tests."""

    def test_multi_ordering_exact_n1_and_tokens(self):
        config = {
            "dataset": {"sample_size": 2},
            "experiment": {
                "generations_per_question": 4,
                "inference_budgets": [1, 3],
                "shuffle_seed": 42,
                "n_orderings": 20,
            },
        }
        dataset_df = pd.DataFrame([
            {"question_id": 1, "question": "Q1", "gold_answer": "10"},
            {"question_id": 2, "question": "Q2", "gold_answer": "20"},
        ])
        # Q1 has 3/4 correct (0.75 at N=1); Q2 has 1/4 correct (0.25 at N=1) -> mean N=1 = 0.50
        gens = []
        for q_id, ans_list in [(1, ["10", "10", "10", "9"]), (2, ["20", "1", "2", "3"])]:
            for g_id, ans in enumerate(ans_list, 1):
                gens.append({
                    "question_id": q_id,
                    "generation_id": g_id,
                    "custom_id": f"gsm8k_q{q_id:06d}_g{g_id:04d}",
                    "request_ok": True,
                    "error": None,
                    "raw_response": f"FINAL_ANSWER: {ans}",
                    "parsed_answer": ans,
                    "answer_extraction_method": "FINAL_ANSWER",
                    "parse_success": True,
                    "prompt_tokens": 50,
                    "completion_tokens": 100,
                    "total_tokens": 150,
                })
        gens_df = pd.DataFrame(gens)
        _, long_df = run_evaluation(gens_df, dataset_df, config)

        summary = compute_accuracy(long_df)
        tok_summary = compute_token_summary(long_df)
        assert summary.loc[summary["N"] == 1, "accuracy"].iloc[0] == 0.5
        assert tok_summary.loc[tok_summary["N"] == 1, "mean_total_tokens"].iloc[0] == 150.0
        assert tok_summary.loc[tok_summary["N"] == 3, "mean_total_tokens"].iloc[0] == 450.0

    def test_paired_comparison_and_marginal_gains(self):
        a = [1.0] * 18 + [0.0] * 2
        b = [0.0] * 10 + [1.0] * 2 + [0.0] * 8
        res = paired_comparison_test(a, b, n_bootstrap=500, n_permutations=500, seed=42)
        assert abs(res["delta"] - 0.8) < 1e-9
        assert res["ci_lower"] > 0.5
        assert res["p_value"] < 0.01

        long_a = pd.DataFrame({
            "question_id": [1, 2, 3, 4] * 2,
            "N": [1] * 4 + [3] * 4,
            "correct": [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        })
        long_b = pd.DataFrame({
            "question_id": [1, 2, 3, 4] * 2,
            "N": [1] * 4 + [3] * 4,
            "correct": [0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        })
        gains = compute_paired_marginal_gains(long_a, n_bootstrap=200, n_permutations=200, seed=42)
        assert len(gains) == 1
        assert abs(gains.iloc[0]["delta_accuracy"] - 0.5) < 1e-9

        pairwise = compute_paired_model_comparisons(
            {"m1": long_a, "m2": long_b}, budgets=[1, 3], n_bootstrap=200, n_permutations=200, seed=42
        )
        assert len(pairwise) == 2
        assert list(pairwise["N"]) == [1, 3]


class TestMath500Support:
    """Tests for MATH-500 benchmark config, dataset sampling, LaTeX parsing, and evaluation."""

    def test_apply_benchmark_config_math500(self):
        base = load_config()
        m_cfg = apply_benchmark_config(base, "math500")
        assert base["dataset"]["name"] == "gsm8k"  # original untouched
        assert m_cfg["experiment"]["benchmark"] == "math500"
        assert m_cfg["dataset"]["answer_mode"] == "math"
        assert m_cfg["generation"]["max_tokens"] == 2048
        assert "math500_test_200.csv" in m_cfg["paths"]["dataset_processed"]

    def test_select_math500_stratified(self):
        fake_split = [
            {
                "problem": f"P{i}",
                "solution": f"S{i}",
                "answer": str(i),
                "subject": "Algebra",
                "level": (i % 5) + 1,
                "unique_id": f"id_{i}",
            }
            for i in range(50)
        ]
        df, idxs = select_math500_questions(fake_split, sample_size=20, random_seed=42)
        assert len(df) == 20
        assert len(idxs) == 20
        assert dict(df["level"].value_counts()) == {1: 4, 2: 4, 3: 4, 4: 4, 5: 4}

    def test_math_latex_parsing_and_matching(self):
        assert answers_match(r"\left( 3, \frac{\pi}{2} \right)", r"(3, \frac{\pi}{2})", mode="math")
        assert answers_match(r"\dfrac{1}{2}", "0.5", mode="math")
        assert answers_match(r"\frac12", r"\frac{2}{4}", mode="math")
        assert answers_match(r"45^{\circ}", "45", mode="math")
        assert not answers_match("1/2", "0.5", mode="numeric")

        ans, method = extract_model_answer("Step 1...\n\\boxed{\\frac{3}{4}}", mode="math")
        assert ans == r"\frac{3}{4}"
        assert method == "BOXED"

    def test_math500_parse_and_evaluate(self, tmp_path):
        raw_path = tmp_path / "math500_results.jsonl"
        lines = []
        for g in (1, 2):
            rec = format_result_record(
                custom_id=f"math500_q000001_g{g:04d}",
                model_id="qwen2.5:7b",
                content=r"Reasoning...\nFINAL_ANSWER: \left(3, \frac{\pi}{2}\right)",
                finish_reason="stop",
                prompt_tokens=80,
                completion_tokens=120,
            )
            lines.append(json.dumps(rec))
        raw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cfg = {
            "dataset": {"sample_size": 1, "answer_mode": "math"},
            "experiment": {
                "generations_per_question": 2,
                "inference_budgets": [1, 2],
                "shuffle_seed": 42,
                "n_orderings": 4,
            },
        }
        parsed = parse_sheshnag_results(raw_path, cfg)
        assert list(parsed["question_id"]) == [1, 1]
        assert bool(parsed["parse_success"].all())

        ds = pd.DataFrame([{"question_id": 1, "question": "Q1", "gold_answer": r"(3, \dfrac{\pi}{2})"}])
        _, long_df = run_evaluation(parsed, ds, cfg)
        summary = compute_accuracy(long_df)
        assert (summary["accuracy"] == 1.0).all()

    def test_verify_ollama_gpu_rejects_cpu_offload(self, monkeypatch):
        import io
        import pytest
        import urllib.request

        def make_urlopen(size_vram, size):
            def fake_urlopen(req_or_url, timeout=30):
                url = req_or_url.full_url if hasattr(req_or_url, "full_url") else str(req_or_url)
                if url.endswith("/api/generate"):
                    return io.BytesIO(b"{}")
                payload = json.dumps({"models": [{"name": "phi4-mini:latest", "size": size, "size_vram": size_vram}]})
                return io.BytesIO(payload.encode("utf-8"))
            return fake_urlopen

        monkeypatch.setattr(urllib.request, "urlopen", make_urlopen(2_700_000_000, 2_700_000_000))
        assert verify_ollama_gpu("phi4-mini", "http://127.0.0.1:11434/v1") == 1.0

        monkeypatch.setattr(urllib.request, "urlopen", make_urlopen(1_500_000_000, 2_700_000_000))
        with pytest.raises(RuntimeError, match="GPU required"):
            verify_ollama_gpu("phi4-mini", "http://127.0.0.1:11434/v1")

        monkeypatch.setattr(urllib.request, "urlopen", make_urlopen(0, 2_700_000_000))
        with pytest.raises(RuntimeError, match="GPU required"):
            verify_ollama_gpu("phi4-mini", "http://127.0.0.1:11434/v1")

