"""Factory helpers for inference-engine provider adapters."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

from app.core.config import settings
from app.services.inference.base import InferenceEngine

logger = logging.getLogger(__name__)


def pick_configured_adapter(model_name: str) -> Tuple[InferenceEngine, str]:
    """Pick the first configured provider adapter when provider='auto'."""
    if settings.HF_TOKEN:
        from app.services.inference.hf_api_engine import HFAPIEngine

        return HFAPIEngine(model_name=model_name), "hf_api"

    errors: list[str] = []
    if settings.OPENROUTER_API_KEY:
        try:
            from app.services.inference.openrouter_engine import OpenRouterEngine

            return OpenRouterEngine(model_name=model_name), "openrouter"
        except Exception as exc:
            logger.warning("Could not init OpenRouter: %s", type(exc).__name__)
            errors.append(f"openrouter={type(exc).__name__}")

    if settings.GROQ_API_KEY:
        try:
            from app.services.inference.groq_engine import GroqEngine

            return GroqEngine(model_name=model_name), "groq"
        except Exception as exc:
            logger.warning("Could not init Groq: %s", type(exc).__name__)
            errors.append(f"groq={type(exc).__name__}")

    if errors:
        raise ValueError(
            "No usable provider adapter could be initialized. " + "; ".join(errors)
        )

    raise ValueError(
        "No LLM provider credentials configured for provider='auto'. "
        "Set HF_TOKEN, OPENROUTER_API_KEY, or GROQ_API_KEY, "
        "or use a custom provider in development."
    )


def create_inference_engine(
    *,
    model_name: str,
    provider_value: str,
    custom_base_url: Optional[str] = None,
    custom_api_key: Optional[str] = None,
) -> Tuple[InferenceEngine, str]:
    """Create the requested provider adapter and human-readable engine label."""
    from app.services.inference.mock_engine import MockEngine

    if provider_value == "mock":
        return MockEngine(), "mock"

    if provider_value == "custom" and not custom_base_url:
        raise ValueError(
            "Custom provider runs require endpoint credentials on this request."
        )

    if provider_value == "auto" and "mock" in model_name.lower():
        return MockEngine(), "mock"

    if provider_value == "custom":
        from app.services.inference.openai_engine import OpenAIEngine

        assert custom_base_url is not None
        return OpenAIEngine(
            base_url=custom_base_url,
            api_key=custom_api_key,
            model_name=model_name,
        ), "custom"

    if provider_value == "openrouter":
        from app.services.inference.openrouter_engine import OpenRouterEngine

        return OpenRouterEngine(model_name=model_name), "openrouter"

    if provider_value == "groq":
        from app.services.inference.groq_engine import GroqEngine

        return GroqEngine(model_name=model_name), "groq"

    if provider_value == "auto":
        return pick_configured_adapter(model_name)

    if provider_value == "hf_api":
        from app.services.inference.hf_api_engine import HFAPIEngine

        return HFAPIEngine(model_name=model_name), "hf_api"

    raise ValueError(f"Unsupported inference provider: {provider_value}")
