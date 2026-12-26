from __future__ import annotations

import random
import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


class RespectfulHttpClient:
    """Small synchronous client with bounded retries and Retry-After support."""

    def __init__(
        self,
        *,
        user_agent: str,
        timeout_seconds: float = 60,
        attempts: int = 4,
    ) -> None:
        self.attempts = attempts
        self.client = httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": user_agent, "Accept": "*/*"},
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> RespectfulHttpClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self.attempts):
            try:
                response = self.client.get(url, **kwargs)
                if response.status_code not in {429, 500, 502, 503, 504}:
                    response.raise_for_status()
                    return response
                last_error = httpx.HTTPStatusError(
                    f"retryable HTTP {response.status_code}",
                    request=response.request,
                    response=response,
                )
                delay = self._retry_delay(response, attempt)
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = error
                delay = min(30.0, (2**attempt) + random.uniform(0.1, 0.8))
            if attempt + 1 < self.attempts:
                time.sleep(delay)
        if last_error is None:
            raise RuntimeError(f"request failed without a captured error: {url}")
        raise last_error

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(120.0, float(retry_after))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    return min(120.0, max(0.0, retry_at.timestamp() - time.time()))
                except (TypeError, ValueError):
                    pass
        return min(30.0, (2**attempt) + random.uniform(0.1, 0.8))
