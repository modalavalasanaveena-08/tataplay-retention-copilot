import os
import time
import warnings
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"


def _post_request(url: str, headers: dict, payload: dict):
    """Route to mock_llm by default, or real requests.post when LLM_MODE=live."""
    if os.getenv("LLM_MODE", "").lower() == "live":
        return requests.post(url, headers=headers, json=payload, timeout=30)
    return mock_llm.post(url, headers=headers, json=payload)


def call_llm(
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 300,
    url: str | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> tuple[str, int]:
    """Call chat-completion API with 429 exponential-backoff retries."""
    is_live = os.getenv("LLM_MODE", "").lower() == "live"
    target_url = url if url is not None else (os.getenv("LLM_BASE_URL", mock_llm.URL) if is_live else mock_llm.URL)
    key = api_key if api_key is not None else (os.getenv("LLM_API_KEY", "") if is_live else "mock-offline-key")

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    recovered_429 = 0
    for attempt in range(MAX_RETRIES + 1):
        resp = _post_request(target_url, headers, payload)
        if resp.status_code == 200:
            choice = resp.json()["choices"][0]
            if choice.get("finish_reason") == "length":
                warnings.warn(f"Truncated response (finish_reason='length') at max_tokens={max_tokens}.", RuntimeWarning)
            return choice["message"]["content"], recovered_429

        if resp.status_code == 429:
            if attempt < MAX_RETRIES:
                recovered_429 += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"HTTP 429: Rate limit exceeded after {MAX_RETRIES} retries.")

        if resp.status_code in (400, 401, 404):
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.json().get('error', {}).get('message', resp.text)}")

        raise RuntimeError(f"Unexpected HTTP {resp.status_code}: {resp.text}")
