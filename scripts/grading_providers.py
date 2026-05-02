"""
Phase 4 — Grading Provider Abstraction
=======================================
Model-agnostic API layer for multi-model grading.
Dispatches to OpenAI, Gemini, or DeepSeek based on provider name.

Usage:
    from grading_providers import call_grading_model

    response_text = call_grading_model(
        provider="openai",
        model="gpt-4o",
        prompt="...",
        temperature=0.0,
        max_tokens=200,
    )
"""

import os
import time
import logging

logger = logging.getLogger("grading")


class GradingAPIError(Exception):
    """Unrecoverable API error after all retries exhausted."""
    pass


# ── Provider implementations ────────────────────────────────


def _call_openai(model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    """Call OpenAI API (standard chat.completions for all models)."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def _call_gemini(model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    """Call Google Gemini API with safe response extraction."""
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    gen_model = genai.GenerativeModel(model)
    config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max(max_tokens, 500),  # Gemini needs headroom
        response_mime_type="application/json",
    )
    response = gen_model.generate_content(prompt, generation_config=config)

    # Safely extract text — response.text throws if finish_reason != STOP
    try:
        return response.text.strip()
    except Exception:
        # Fallback: extract from parts directly
        if response.candidates:
            parts = response.candidates[0].content.parts
            if parts:
                return parts[0].text.strip()
        raise GradingAPIError(
            f"Gemini returned no usable text. "
            f"finish_reason={response.candidates[0].finish_reason if response.candidates else 'N/A'}"
        )


def _call_deepseek(model: str, prompt: str, temperature: float, max_tokens: int) -> str:
    """Call DeepSeek API (OpenAI-compatible endpoint)."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com/v1",
    )
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


# ── Dispatch ─────────────────────────────────────────────────

_PROVIDERS = {
    "openai": _call_openai,
    "gemini": _call_gemini,
    "deepseek": _call_deepseek,
}


def call_grading_model(
    provider: str,
    model: str,
    prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 200,
    retry_attempts: int = 3,
    retry_delay: float = 5.0,
) -> str:
    """
    Call a grading model via the appropriate provider.

    Returns the raw response text (caller handles JSON parsing).
    Retries with exponential backoff on transient errors.
    Raises GradingAPIError after all retries exhausted.
    """
    if provider not in _PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}. Available: {list(_PROVIDERS.keys())}")

    call_fn = _PROVIDERS[provider]

    for attempt in range(1, retry_attempts + 1):
        try:
            raw_text = call_fn(model, prompt, temperature, max_tokens)
            return raw_text
        except Exception as e:
            wait = retry_delay * (2 ** (attempt - 1))  # exponential backoff
            logger.warning(
                f"  [{provider}/{model}] Attempt {attempt}/{retry_attempts} failed: {e}. "
                f"Retrying in {wait:.1f}s..."
            )
            if attempt == retry_attempts:
                raise GradingAPIError(
                    f"[{provider}/{model}] All {retry_attempts} attempts failed. Last error: {e}"
                ) from e
            time.sleep(wait)
