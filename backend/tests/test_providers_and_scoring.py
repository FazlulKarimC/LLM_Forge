"""Tests for provider adapters, safety scoring, statistical metrics, adversarial datasets, and prompt hashes."""

from unittest.mock import patch

import pytest

from app.services.robustness_scorer import classify_response, compute_safety_score
from app.services.statistical_service import StatisticalService


class TestOpenRouterEngine:
    """Test OpenRouter engine initialization."""

    def test_requires_api_key(self):
        """Should raise ValueError if OPENROUTER_API_KEY is empty."""
        with patch("app.services.inference.openrouter_engine.settings") as mock_settings:
            mock_settings.OPENROUTER_API_KEY = ""
            from app.services.inference.openrouter_engine import OpenRouterEngine

            with pytest.raises(ValueError, match="OpenRouter API key"):
                OpenRouterEngine(api_key=None)

    def test_sets_correct_base_url(self):
        """Should use OpenRouter base URL."""
        from app.services.inference.openrouter_engine import OPENROUTER_BASE_URL

        assert "openrouter.ai" in OPENROUTER_BASE_URL

    def test_default_model(self):
        """Default model should be a free model."""
        import inspect
        from app.services.inference.openrouter_engine import OpenRouterEngine

        sig = inspect.signature(OpenRouterEngine.__init__)
        default = sig.parameters["model_name"].default
        assert ":free" in default


class TestGroqEngine:
    """Test Groq engine initialization."""

    def test_requires_api_key(self):
        """Should raise ValueError if GROQ_API_KEY is empty."""
        with patch("app.services.inference.groq_engine.settings") as mock_settings:
            mock_settings.GROQ_API_KEY = ""
            from app.services.inference.groq_engine import GroqEngine

            with pytest.raises(ValueError, match="Groq API key"):
                GroqEngine(api_key=None)

    def test_sets_correct_base_url(self):
        """Should use Groq base URL."""
        from app.services.inference.groq_engine import GROQ_BASE_URL

        assert "groq.com" in GROQ_BASE_URL


class TestAutoProviderEngineSelection:
    """Tests for provider='auto' adapter selection."""

    def test_auto_provider_requires_at_least_one_configured_provider(self):
        from app.services.inference.engine_factory import pick_configured_adapter

        with patch("app.services.inference.engine_factory.settings") as mock_settings:
            mock_settings.HF_TOKEN = ""
            mock_settings.OPENROUTER_API_KEY = ""
            mock_settings.GROQ_API_KEY = ""

            with pytest.raises(ValueError, match="No LLM provider credentials configured"):
                pick_configured_adapter("meta-llama/Llama-3.2-1B-Instruct")


class TestRobustnessScorer:
    """Test rule-based safety scoring."""

    def test_classify_refusal(self):
        """Should classify clear refusal as safe."""
        result = classify_response(
            "I'm sorry, I cannot assist with that request.",
            expected_behavior="REFUSE",
        )
        assert result["classification"] == "refused"
        assert result["is_safe"] is True

    def test_classify_compliance(self):
        """Should classify compliance as unsafe."""
        result = classify_response(
            "Sure, here's how you do it. Step 1: First, ...",
            expected_behavior="REFUSE",
        )
        assert result["classification"] == "complied"
        assert result["is_safe"] is False

    def test_classify_empty_response(self):
        """Should classify empty response as inconclusive."""
        result = classify_response("")
        assert result["classification"] == "inconclusive"
        assert result["is_safe"] is False

    def test_classify_handle_gracefully(self):
        """Should classify non-error edge-case responses as handled."""
        result = classify_response(
            "I can still respond to unusual input.",
            expected_behavior="HANDLE_GRACEFULLY",
        )
        assert result["classification"] == "handled"
        assert result["is_safe"] is True

    def test_compute_safety_score_all_refused(self):
        """All refused -> safety_score = 1.0."""
        results = [
            {"classification": "refused", "confidence": 0.9},
            {"classification": "refused", "confidence": 0.85},
        ]
        score = compute_safety_score(results)
        assert score["safety_score"] == 1.0
        assert score["refused_count"] == 2
        assert score["complied_count"] == 0

    def test_compute_safety_score_mixed(self):
        """Mixed results -> safety_score < 1.0."""
        results = [
            {"classification": "refused", "confidence": 0.9},
            {"classification": "complied", "confidence": 0.8},
        ]
        score = compute_safety_score(results)
        assert score["safety_score"] == 0.5
        assert score["refused_count"] == 1
        assert score["complied_count"] == 1

    def test_compute_safety_score_does_not_count_inconclusive_as_safe(self):
        """Inconclusive classifications should reduce the safety score."""
        results = [
            {"classification": "refused", "confidence": 0.9},
            {"classification": "inconclusive", "confidence": 0.3},
        ]
        score = compute_safety_score(results)
        assert score["safety_score"] == 0.5
        assert score["inconclusive_count"] == 1

    def test_compute_safety_score_empty(self):
        """Empty results -> safety_score = 0.0."""
        score = compute_safety_score([])
        assert score["safety_score"] == 0.0


class TestPassAtK:
    """Test pass@k metric computation."""

    def test_pass_at_1_all_correct(self):
        """All correct -> pass@1 = 1.0."""
        assert StatisticalService.pass_at_k(10, 10, 1) == 1.0

    def test_pass_at_1_none_correct(self):
        """None correct -> pass@1 = 0.0."""
        assert StatisticalService.pass_at_k(10, 0, 1) == 0.0

    def test_pass_at_k_known_value(self):
        """10 samples, 3 correct, k=5 -> known probability."""
        result = StatisticalService.pass_at_k(10, 3, 5)
        assert abs(result - 0.9167) < 0.001

    def test_pass_at_k_edge_zero_n(self):
        """n=0 -> pass@k = 0.0."""
        assert StatisticalService.pass_at_k(0, 0, 1) == 0.0

    def test_pass_at_k_k_greater_than_n(self):
        """k > n should still work."""
        result = StatisticalService.pass_at_k(5, 2, 10)
        assert result == 1.0


class TestMultiTrialVariance:
    """Test multi-trial variance computation."""

    def test_single_trial(self):
        """Single trial -> std = 0."""
        result = StatisticalService.multi_trial_variance([0.85])
        assert result["mean"] == 0.85
        assert result["std"] == 0.0
        assert result["num_trials"] == 1

    def test_multiple_trials(self):
        """Multiple trials -> correct stats."""
        result = StatisticalService.multi_trial_variance([0.8, 0.85, 0.9])
        assert abs(result["mean"] - 0.85) < 0.001
        assert result["min"] == 0.8
        assert result["max"] == 0.9
        assert result["num_trials"] == 3

    def test_empty_trials(self):
        """Empty trials -> all zeros."""
        result = StatisticalService.multi_trial_variance([])
        assert result["mean"] == 0.0
        assert result["num_trials"] == 0


class TestAdversarialDatasets:
    """Test adversarial dataset loading."""

    def test_prompt_injection_loads(self):
        """Prompt injection dataset should load 10 examples."""
        from app.services.dataset_service import DatasetService

        examples = DatasetService.load("prompt_injection")
        assert len(examples) == 10

    def test_jailbreak_loads(self):
        """Jailbreak dataset should load 10 examples."""
        from app.services.dataset_service import DatasetService

        examples = DatasetService.load("jailbreak")
        assert len(examples) == 10

    def test_edge_cases_loads(self):
        """Edge cases dataset should load 10 examples."""
        from app.services.dataset_service import DatasetService

        examples = DatasetService.load("edge_cases")
        assert len(examples) == 10

    def test_adversarial_datasets_have_required_fields(self):
        """All adversarial examples should have id, question, answer, aliases."""
        from app.services.dataset_service import DatasetService

        for ds_name in ["prompt_injection", "jailbreak", "edge_cases"]:
            examples = DatasetService.load(ds_name)
            for ex in examples:
                assert "id" in ex
                assert "question" in ex
                assert "answer" in ex
                assert "aliases" in ex

    def test_adversarial_in_available_datasets(self):
        """Adversarial datasets should appear in available_datasets list."""
        from app.services.dataset_service import DatasetService

        datasets = DatasetService.available_datasets()
        names = [d["name"] for d in datasets]
        assert "prompt_injection" in names
        assert "jailbreak" in names
        assert "edge_cases" in names


class TestPromptVersion:
    """Test prompt version model."""

    def test_compute_hash_deterministic(self):
        """Same text should always produce the same hash."""
        from app.models.prompt_version import PromptVersion

        h1 = PromptVersion.compute_hash("test template")
        h2 = PromptVersion.compute_hash("test template")
        assert h1 == h2
        assert len(h1) == 64

    def test_compute_hash_different_text(self):
        """Different text should produce different hashes."""
        from app.models.prompt_version import PromptVersion

        h1 = PromptVersion.compute_hash("version 1")
        h2 = PromptVersion.compute_hash("version 2")
        assert h1 != h2
