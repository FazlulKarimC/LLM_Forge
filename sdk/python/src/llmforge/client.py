import math
import os
import re
from collections import OrderedDict
from typing import Any
from urllib.parse import quote, urlparse

import httpx

from .models import Evaluation, Prompt


class LLMForgeError(Exception):
    """Transport, authentication, or server error; never contains request bodies."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class LLMForge:
    """Synchronous SDK. Use a context manager to close HTTP resources."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float = 10,
        transport: httpx.BaseTransport | None = None,
    ):
        self._key = api_key or os.getenv("LLMFORGE_API_KEY", "")
        if not self._key.strip():
            raise ValueError("Set LLMFORGE_API_KEY or pass api_key")
        url = (
            base_url or os.getenv("LLMFORGE_URL", "http://localhost:8000/api/v1")
        ).rstrip("/")
        parsed = urlparse(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "base_url must be an HTTP(S) API root without credentials, query or fragment"
            )
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be positive")
        self._http = httpx.Client(
            base_url=url + "/",
            headers={"Authorization": "Bearer " + self._key},
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )
        self._cache: OrderedDict[str, tuple[str, Prompt]] = OrderedDict()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def close(self):
        self._cache.clear()
        self._http.close()

    def _request(
        self, method, path, *, params=None, body=None, headers=None, allow_304=False
    ):
        try:
            response = self._http.request(
                method, path, params=params, json=body, headers=headers
            )
        except httpx.HTTPError:
            raise LLMForgeError(
                "Could not reach LLMForge. Check its URL and availability; no request was retried."
            ) from None
        if allow_304 and response.status_code == 304:
            return response
        if not 200 <= response.status_code < 300:
            try:
                message = response.json().get("message") or response.json().get(
                    "detail"
                )
            except (ValueError, AttributeError):
                message = None
            message = (
                message if isinstance(message, str) else "LLMForge rejected the request"
            )
            secrets = [self._key]
            if isinstance(body, dict) and isinstance(body.get("api_key"), str):
                secrets.append(body["api_key"])
            for secret in secrets:
                if isinstance(secret, str) and secret:
                    message = message.replace(secret, "[redacted]")
            raise LLMForgeError(
                f"HTTP {response.status_code}: {message[:1000]}", response.status_code
            )
        return response

    @staticmethod
    def _json(response):
        try:
            return response.json()
        except ValueError:
            raise LLMForgeError("LLMForge returned invalid JSON") from None

    def get_prompt(
        self, name: str, *, label: str | None = None, version: int | None = None
    ) -> Prompt:
        if (
            not name
            or any(segment in ("", ".", "..") for segment in name.split("/"))
            or any(ord(char) < 32 for char in name)
        ):
            raise ValueError("Use a valid prompt name or folder/name path")
        if label is not None and version is not None:
            raise ValueError("Choose a label or a version, not both")
        if (
            label is not None
            and (
                not isinstance(label, str)
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", label)
            )
        ) or (version is not None and (type(version) is not int or version < 1)):
            raise ValueError("Use a valid label or a positive version number")
        params = (
            {"version": version}
            if version is not None
            else {"label": label or "production"}
        )
        cache_key = f"{name}|{params}"
        cached = self._cache.get(cache_key)
        try:
            response = self._request(
                "GET",
                "sdk/prompts/" + quote(name, safe=""),
                params=params,
                headers={"If-None-Match": cached[0]} if cached else None,
                allow_304=True,
            )
        except LLMForgeError:
            self._cache.pop(cache_key, None)
            raise
        if response.status_code == 304:
            if cached is None:
                raise LLMForgeError("Unexpected cache response")
            self._cache.move_to_end(cache_key)
            return cached[1]
        data = self._json(response)
        prompt = self._snapshot(data)
        etag = response.headers.get("etag")
        self._cache.pop(cache_key, None)
        if etag:
            self._cache[cache_key] = (etag, prompt)
            self._cache.move_to_end(cache_key)
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        return prompt

    def create_prompt(
        self,
        name: str,
        prompt: str | list[dict[str, str]],
        *,
        config: dict | None = None,
        labels: list[str] | None = None,
        tags: list[str] | None = None,
        commit_message: str = "",
        template_format: str = "mustache",
        base_version: int | None = None,
    ) -> Prompt:
        """Create a named prompt or its next immutable version. Requires prompts:write."""
        body = {
            "name": name,
            "prompt_type": "text" if isinstance(prompt, str) else "chat",
            "template_text": prompt if isinstance(prompt, str) else "",
            "messages": [] if isinstance(prompt, str) else prompt,
            "config": config or {},
            "labels": labels or [],
            "description": commit_message,
            "template_format": template_format,
            "base_version": base_version,
        }
        if tags is not None:
            body["tags"] = tags
        data = self._json(self._request("POST", "sdk/prompts", body=body))
        self._cache.clear()
        return self._snapshot(data)

    def list_prompts(
        self,
        *,
        tag: str | None = None,
        label: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List active prompts and their labels/tags, with server-side filtering."""
        return self._json(
            self._request(
                "GET",
                "sdk/prompts",
                params={
                    "offset": offset,
                    "limit": limit,
                    **({"tag": tag} if tag else {}),
                    **({"label": label} if label else {}),
                },
            )
        )

    def set_prompt_label(self, name: str, version: int, label: str) -> Prompt:
        """Move a label to a saved version, including rollback. Requires prompts:write."""
        if (
            not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", label)
            or label == "latest"
        ):
            raise ValueError("Use a mutable label; latest is automatic")
        data = self._json(
            self._request(
                "PUT",
                "sdk/prompts/"
                + quote(name, safe="")
                + "/labels/"
                + quote(label, safe=""),
                body={"version": version},
            )
        )
        self._cache.clear()
        return self._snapshot(data)

    @staticmethod
    def _snapshot(data):
        try:
            return Prompt(
                **{
                    key: data[key]
                    for key in (
                        "id",
                        "prompt_id",
                        "name",
                        "version",
                        "template_text",
                        "template_format",
                    )
                },
                variables=tuple(data["variables"]),
                prompt_type=data.get("prompt_type", "text"),
                messages=tuple(data.get("messages", [])),
                config=data.get("config", {}),
                labels=tuple(data.get("labels", [])),
                tags=tuple(data.get("tags", [])),
                description=data.get("description") or "",
                sha256_hash=data.get("sha256_hash", ""),
            )
        except (KeyError, TypeError):
            raise LLMForgeError(
                "LLMForge returned an invalid prompt snapshot"
            ) from None

    def get_evaluation(self, run_id: str) -> Evaluation:
        data = self._json(
            self._request("GET", "sdk/evaluations/runs/" + quote(run_id, safe=""))
        )
        try:
            result = Evaluation(
                run=data["run"],
                results=data["results"],
                score_summary=data.get("score_summary", []),
            )
            if result.status not in (
                "queued",
                "running",
                "completed",
                "failed",
                "cancelled",
            ) or not isinstance(result.results, list):
                raise ValueError("Invalid evaluation shape")
            return result
        except (KeyError, TypeError, ValueError):
            raise LLMForgeError(
                "LLMForge returned an invalid evaluation response"
            ) from None

    def get_evaluation_summary(self, run_id: str) -> dict:
        """Read summary metrics and token usage without downloading per-case rows."""
        return self._json(self._request("GET", "sdk/evaluations/runs/" + quote(run_id, safe="") + "/summary"))

    def list_evaluation_cases(self, run_id: str, *, offset: int = 0, limit: int = 25, filter: str = "all", reference_id: str | None = None) -> dict:
        params = {"offset": offset, "limit": limit, "filter": filter}
        if reference_id:
            params["reference_id"] = reference_id
        return self._json(self._request("GET", "sdk/evaluations/runs/" + quote(run_id, safe="") + "/cases", params=params))

    def get_evaluation_case(self, run_id: str, case_index: int) -> dict:
        return self._json(self._request("GET", "sdk/evaluations/runs/" + quote(run_id, safe="") + "/cases/" + str(case_index)))

    def submit_evaluation(
        self,
        prompt_version_id: str,
        *,
        dataset_name: str,
        model: str,
        results: list[dict],
        dataset_fingerprint: str | None = None,
        scoring_fingerprint: str | None = None,
        metrics: dict[str, float] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Persist locally computed per-case outputs/checks for dashboard inspection."""
        body: dict[str, Any] = {
            "prompt_version_id": prompt_version_id,
            "dataset_name": dataset_name,
            "model": model,
            "results": results,
            "metrics": metrics or {},
        }
        if dataset_fingerprint is not None:
            body["dataset_fingerprint"] = dataset_fingerprint
        if scoring_fingerprint is not None:
            body["scoring_fingerprint"] = scoring_fingerprint
        return self._json(
            self._request(
                "POST",
                "sdk/evaluations/submissions",
                body=body,
                headers={"Idempotency-Key": idempotency_key} if idempotency_key else None,
            )
        )


    def submit_local_evaluation(
        self, prompt_version_id: str, *, dataset_name: str,
        dataset_fingerprint: str, scoring_fingerprint: str, model: str,
        total: int, completed: int, passed: int, errors: int,
        status: str = "completed", metrics: dict[str, float] | None = None,
        idempotency_key: str | None = None,
    ) -> dict:
        """Upload a content-free local report; never creates a hosted dataset."""
        body = {
            "prompt_version_id": prompt_version_id, "dataset_name": dataset_name,
            "dataset_fingerprint": dataset_fingerprint, "scoring_fingerprint": scoring_fingerprint,
            "model": model, "total": total, "completed": completed,
            "passed": passed, "errors": errors, "status": status, "metrics": metrics or {},
        }
        return self._json(self._request(
            "POST", "sdk/evaluations/local-reports", body=body,
            headers={"Idempotency-Key": idempotency_key} if idempotency_key else None,
        ))

    def evaluate_local(self, prompt, cases, **kwargs):
        """Run task/evaluator callbacks locally and optionally upload the summary."""
        from .local import evaluate_local
        return evaluate_local(self, prompt, cases, **kwargs)
