# src/gmit/utils/llm_router.py
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)


class RateLimitOrTransient(Exception):
    """Marker for retryable LLM errors."""

    pass


@dataclass
class RetryConfig:
    max_attempts: int = 6
    backoff_base: float = 0.8
    backoff_cap: float = 8.0
    jitter: float = 0.25


@dataclass
class LLMRouter:
    provider: str
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    retry: RetryConfig = field(default_factory=RetryConfig)
    force: bool = False  # if True, don't stop on 429; keep retrying up to max_attempts
    force_seconds: float = 0  # optional extra sleep between forced retries

    # --------------- internal helpers ---------------

    def _resolve_api_key(self) -> str:
        """
        Return a non-empty API key or raise a clear error.
        For Mistral we accept either explicit self.api_key or env MISTRAL_API_KEY.
        We *do not* silently pass an empty key to the SDK.
        """
        key = (self.api_key or "").strip()
        if key:
            return key
        if self.provider.lower() == "mistral":
            env_key = (os.getenv("MISTRAL_API_KEY", "") or "").strip()
            if env_key:
                return env_key
            # Helpful failure instead of sending "Bearer "
            raise RuntimeError(
                "Missing Mistral API key. Set MISTRAL_API_KEY in your environment "
                "or pass api_key=... to LLMRouter. "
                "See Mistral’s Python example for reading MISTRAL_API_KEY and passing it to the client."
            )

        # --- Groq: read key from env ---
        if self.provider.lower() == "groq":
            env_key = (os.getenv("GROQ_API_KEY", "") or "").strip()
            if env_key:
                return env_key
            raise RuntimeError(
                "Missing Groq API key. Set GROQ_API_KEY in your environment "
                "or pass api_key=... to LLMRouter. "
                "Get a free key at https://console.groq.com/keys"
            )

        # --- vllm / ollama: keyless providers ---
        if self.provider.lower() in ("ollama", "vllm"):
            return ""

        raise RuntimeError(f"Provider '{self.provider}' requires a non-empty api_key.")

    def _client_mistral(self):
        # Local import to avoid hard dependency unless used.
        try:
            from mistralai import Mistral
        except Exception as e:
            raise RuntimeError(
                "Could not import Mistral SDK. Install with: pip install mistralai"
            ) from e

        key = self._resolve_api_key()

        # We only pass it if it's explicitly set, otherwise we let the library use its default
        if self.base_url:
            client = Mistral(api_key=key, server_url=self.base_url)
        else:
            client = Mistral(api_key=key)

        return client

    def _is_rate_limit(self, exc: BaseException) -> bool:
        msg = f"{exc}"
        lower = msg.lower()

        # python's built-in ConnectionError (also works for vLLM/OpenAI client)
        if "Connection refused" in msg or "ConnectionError" in msg:
            return True
        # ollama.ResponseError
        if "ResponseError" in msg:
            return True
        # vLLM can briefly return model-not-found during startup races even after
        # /health and /v1/models are live. Treat that as transient.
        if self.provider.lower() == "vllm" and "does not exist" in lower:
            return True

        # Existing Mistral API errors
        return "429" in msg or "rate" in lower or "capacity" in lower

    def _wait_strategy(self):
        return wait_exponential_jitter(
            initial=self.retry.backoff_base,
            max=self.retry.backoff_cap,
            jitter=self.retry.jitter,
        )

    def _log_retry(self, retry_state):
        last = retry_state.outcome.exception() if retry_state.outcome else None
        attempt = retry_state.attempt_number
        if last:
            print(
                f"[LLMRouter] Retry {attempt}/{self.retry.max_attempts} after error: {last}"
            )

    # --------------- public API ---------------

    def chat(
        self, messages: List[Dict[str, str]], temperature: float = 0.7, **kwargs
    ) -> str:
        """
        Minimal chat wrapper with robust retry and explicit key handling (no empty Bearer).
        """
        provider = self.provider.lower()

        def _call() -> str:
            if provider == "mistral":
                client = self._client_mistral()
                try:
                    res = client.chat.complete(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        **kwargs,
                    )
                    # SDK returns .choices[0].message.content
                    return res.choices[0].message.content
                except Exception as e:
                    # Re-wrap rate limits & transient HTTP for tenacity
                    msg = f"{e}"
                    if self._is_rate_limit(e):
                        raise RateLimitOrTransient(msg)
                    raise

            # --- OLLAMA LOGIC ---
            elif provider == "ollama":
                try:
                    import ollama
                    from ollama import ResponseError
                except ImportError as e:
                    raise RuntimeError(
                        "Ollama provider selected. Install with: pip install ollama"
                    ) from e

                try:
                    # Only pass base_url (as 'host') if it's explicitly set
                    # Otherwise, the client uses the default (http://localhost:11434)
                    client_args = {}
                    if self.base_url:
                        client_args["host"] = self.base_url

                    client = ollama.Client(**client_args)

                    options = {"temperature": temperature}
                    options.update(kwargs)  # <--- Merge kwargs into options

                    res = client.chat(
                        model=self.model,
                        messages=messages,
                        options=options,
                    )
                    # Ollama's response format is different
                    return res["message"]["content"]

                except ResponseError as e:
                    # E.g., model not found
                    raise RateLimitOrTransient(f"Ollama ResponseError: {e}")
                except Exception as e:
                    # E.g., (requests.exceptions.)ConnectionError if server not running
                    if self._is_rate_limit(e):
                        raise RateLimitOrTransient(
                            f"Ollama ConnectionError. Is 'ollama serve' running? Details: {e}"
                        )
                    # Re-raise any other unexpected error
                    raise

            # --- VLLM LOGIC ---
            elif provider == "vllm":
                try:
                    from openai import OpenAI
                except ImportError as e:
                    raise RuntimeError(
                        "vLLM provider selected. Install with: pip install openai"
                    ) from e

                try:
                    #! base_url MUST be set for vLLM, e.g., "http://localhost:8000/v1"
                    if not self.base_url:
                        raise ValueError(
                            "base_url must be set for vLLM provider (e.g., http://localhost:8000/v1)."
                        )

                    client = OpenAI(
                        base_url=self.base_url,
                        api_key="vllm",  # vLLM doesn't require a key
                    )

                    env_max_tokens = os.getenv("LLM_MAX_TOKENS", "").strip()
                    default_max_tokens = 1024
                    if env_max_tokens:
                        try:
                            default_max_tokens = int(env_max_tokens)
                        except ValueError:
                            pass

                    # Build extra_body based on model
                    rep_pen = kwargs.pop("repetition_penalty", 1.15)
                    extra_body = {
                        "repetition_penalty": rep_pen,
                    }

                    # Qwen3.5-specific: official non-thinking recommended params
                    # (must check before "qwen3" since "qwen3.5" also contains "qwen3")
                    if "qwen3.5" in self.model.lower():
                        extra_body["chat_template_kwargs"] = {
                            "enable_thinking": False,
                        }
                        extra_body["top_k"] = kwargs.pop("top_k", 20)
                        extra_body["min_p"] = kwargs.pop("min_p", 0.0)
                        # Qwen3.5 non-thinking (general) official params
                        if "top_p" not in kwargs:
                            kwargs["top_p"] = 0.8
                        if "presence_penalty" not in kwargs:
                            kwargs["presence_penalty"] = 1.5

                    # Qwen3-specific: official recommended sampling params
                    # + disable thinking mode for cleaner, faster output
                    elif "qwen3" in self.model.lower():
                        extra_body["chat_template_kwargs"] = {
                            "enable_thinking": False,
                        }
                        extra_body["top_k"] = kwargs.pop("top_k", 20)
                        extra_body["min_p"] = kwargs.pop("min_p", 0.0)
                        # Qwen3 non-thinking recommended top_p
                        if "top_p" not in kwargs:
                            kwargs["top_p"] = 0.8

                    res = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=kwargs.pop("max_tokens", default_max_tokens),
                        extra_body=extra_body,
                        **kwargs,
                    )  # ty:ignore[no-matching-overload]
                    return res.choices[0].message.content or ""

                except Exception as e:
                    # Re-wrap connection errors for tenacity
                    if self._is_rate_limit(e):
                        raise RateLimitOrTransient(
                            f"vLLM ConnectionError. Is vLLM server running? Details: {e}"
                        )
                    # Re-raise any other unexpected error
                    raise
            # --- END VLLM LOGIC ---

            # --- GROQ LOGIC ---
            elif provider == "groq":
                try:
                    from openai import OpenAI
                except ImportError as e:
                    raise RuntimeError(
                        "Groq provider selected. Install with: pip install openai"
                    ) from e

                try:
                    api_key = self._resolve_api_key()
                    base_url = self.base_url or "https://api.groq.com/openai/v1"

                    client = OpenAI(base_url=base_url, api_key=api_key)

                    # Groq's OpenAI-compatible chat endpoint does not accept
                    # vLLM-only sampling options that some callers pass.
                    kwargs.pop("repetition_penalty", None)
                    kwargs.pop("top_k", None)
                    kwargs.pop("min_p", None)

                    res = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=kwargs.pop("max_tokens", 1024),
                        **kwargs,
                    )
                    return res.choices[0].message.content or ""

                except Exception as e:
                    if self._is_rate_limit(e):
                        raise RateLimitOrTransient(
                            f"Groq rate limit or transient error: {e}"
                        )
                    raise
            # --- END GROQ LOGIC ---

            raise RuntimeError(f"Unsupported provider: {self.provider}")

        retrying = Retrying(
            stop=stop_after_attempt(self.retry.max_attempts),
            wait=self._wait_strategy(),
            retry=retry_if_exception(self._is_rate_limit),
            reraise=True,
            before_sleep=self._log_retry,
        )

        # Run with retries. If 'force' is set we spin a little between attempts as well.
        for attempt in retrying:
            with attempt:
                out = _call()
                if self.force and self.force_seconds > 0:
                    time.sleep(self.force_seconds)
                return out

        # Should never reach here with reraise=True.
        raise RuntimeError("Retry engine exited unexpectedly.")
