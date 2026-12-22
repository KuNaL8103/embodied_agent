"""Cancellable local Ollama client with schema-constrained JSON generation."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .configuration import LlmConfig

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class LlmError(RuntimeError):
    """Structured local-LLM failure with stable error code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.retryable = bool(retryable)
        self.details = dict(details or {})


@dataclass
class ModelIdentity:
    name: str = ""
    digest: str = ""
    parameter_size: str = ""
    quantization: str = ""
    family: str = ""
    size_bytes: int = 0
    context_length: int = 0
    endpoint: str = ""
    capabilities: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "digest": self.digest,
            "parameter_size": self.parameter_size,
            "quantization": self.quantization,
            "family": self.family,
            "size_bytes": int(self.size_bytes),
            "context_length": int(self.context_length),
            "endpoint": self.endpoint,
        }


@dataclass
class LlmResponse:
    content: str
    model: str
    digest: str = ""
    done_reason: str = ""
    wall_latency_s: float = 0.0
    load_latency_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_duration_s: float = 0.0
    eval_duration_s: float = 0.0
    prompt_eval_duration_s: float = 0.0
    retries_used: int = 0
    raw_stats: dict[str, Any] = field(default_factory=dict)


class _AbortHandle:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conn: Any = None
        self._sock: Any = None
        self.aborted = False

    def attach(self, conn: Any, sock: Any) -> None:
        with self._lock:
            self._conn = conn
            self._sock = sock
            if self.aborted and sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    sock.close()
                except OSError:
                    pass

    def abort(self) -> None:
        with self._lock:
            self.aborted = True
            sock = self._sock
            conn = self._conn
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def _cancel_requested(cancel: Any) -> bool:
    if cancel is None:
        return False
    if hasattr(cancel, "is_set"):
        try:
            return bool(cancel.is_set())
        except Exception:  # noqa: BLE001
            return False
    if callable(cancel):
        try:
            return bool(cancel())
        except Exception:  # noqa: BLE001
            return False
    return False


class OllamaClient:
    """Local loopback Ollama client with bounded retries and cancellation."""

    def __init__(
        self,
        config: LlmConfig,
        *,
        endpoint: str | None = None,
        model: str | None = None,
        expected_digest: str | None = None,
        timeout_s: float | None = None,
        num_thread: int | None = None,
        keep_alive: str | None = None,
    ) -> None:
        self.config = config
        self.endpoint = (endpoint or config.endpoint).rstrip("/")
        parsed = urllib.parse.urlparse(self.endpoint)
        if parsed.scheme != "http" or not parsed.hostname:
            raise LlmError("INVALID_ENDPOINT", f"unsupported Ollama endpoint {self.endpoint!r}")
        if parsed.hostname not in LOCAL_HOSTS:
            raise LlmError(
                "REMOTE_ENDPOINT_REJECTED",
                f"Ollama endpoint must be local loopback, got {parsed.hostname!r}",
            )
        self.host = parsed.hostname
        self.port = int(parsed.port or 11434)
        self.model = model or config.model
        self.expected_digest = (
            config.expected_digest if expected_digest is None else expected_digest
        ).lower()
        self.timeout_s = float(config.timeout_s if timeout_s is None else timeout_s)
        self.num_thread = int(config.num_thread if num_thread is None else num_thread)
        self.keep_alive = config.keep_alive if keep_alive is None else keep_alive
        self._identity_lock = threading.Lock()
        self._identity: ModelIdentity | None = None

    # ------------------------------------------------------------- HTTP helpers
    def _simple_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        *,
        timeout_s: float,
    ) -> tuple[int, dict[str, Any] | str]:
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.endpoint + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                body = response.read().decode("utf-8", errors="replace")
                status = int(response.status)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            status = int(exc.code)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
            raise LlmError(
                "OLLAMA_UNAVAILABLE",
                f"local Ollama endpoint unreachable: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        try:
            parsed: dict[str, Any] | str = json.loads(body) if body else ""
        except json.JSONDecodeError:
            parsed = body
        return status, parsed

    def ping(self, *, timeout_s: float | None = None) -> bool:
        try:
            status, body = self._simple_request(
                "GET",
                "/api/version",
                None,
                timeout_s=float(timeout_s or self.config.http_connect_timeout_s),
            )
        except LlmError:
            return False
        return status == 200 and isinstance(body, dict) and "version" in body

    def list_models(self) -> list[dict[str, Any]]:
        try:
            status, body = self._simple_request(
                "GET",
                "/api/tags",
                None,
                timeout_s=float(config_timeout := max(1.0, self.config.http_connect_timeout_s)),
            )
        except LlmError as exc:
            raise LlmError(
                "OLLAMA_UNAVAILABLE",
                f"Ollama /api/tags failed: {exc.message}",
                retryable=True,
            ) from exc
        if status != 200 or not isinstance(body, dict):
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                f"unexpected /api/tags response (status={status})",
                details={"status": status, "body": str(body)[:500]},
            )
        models = body.get("models")
        if not isinstance(models, list):
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                "/api/tags response missing 'models' list",
            )
        return [dict(item) for item in models if isinstance(item, dict)]

    def model_identity(self, *, refresh: bool = False) -> ModelIdentity:
        with self._identity_lock:
            if self._identity is not None and not refresh:
                return self._identity
        try:
            models = self.list_models()
        except LlmError as exc:
            if exc.code == "OLLAMA_UNAVAILABLE":
                raise
            raise LlmError(
                "OLLAMA_UNAVAILABLE",
                f"could not query local Ollama models: {exc.message}",
                retryable=exc.retryable,
                details=exc.details,
            ) from exc
        selected: dict[str, Any] | None = None
        for item in models:
            name = str(item.get("name") or item.get("model") or "")
            if name == self.model or (":" not in self.model and name == f"{self.model}:latest"):
                selected = item
                break
        if selected is None:
            available = sorted(str(item.get("name") or item.get("model") or "") for item in models)
            raise LlmError(
                "MODEL_UNAVAILABLE",
                f"Ollama model {self.model!r} is not installed locally "
                f"(available: {', '.join(available) or 'none'})",
                details={"available": available, "model": self.model},
            )
        digest = str(selected.get("digest") or "")
        if self.expected_digest and digest.lower() != self.expected_digest:
            raise LlmError(
                "MODEL_DIGEST_MISMATCH",
                f"model {self.model!r} digest {digest} does not match configured "
                f"expected digest {self.expected_digest}",
                details={"model": self.model, "digest": digest, "expected": self.expected_digest},
            )
        details = selected.get("details") or {}
        identity = ModelIdentity(
            name=str(selected.get("name") or self.model),
            digest=digest,
            parameter_size=str(details.get("parameter_size") or ""),
            quantization=str(details.get("quantization_level") or ""),
            family=str(details.get("family") or ""),
            size_bytes=int(selected.get("size") or 0),
            context_length=int(details.get("context_length") or 0),
            endpoint=self.endpoint,
            capabilities=[str(v) for v in (selected.get("capabilities") or [])],
        )
        with self._identity_lock:
            self._identity = identity
        return identity

    def unload_model(self, *, timeout_s: float = 5.0) -> bool:
        """Best-effort explicit unload using keep_alive=0."""

        try:
            status, _body = self._simple_request(
                "POST",
                "/api/generate",
                {"model": self.model, "keep_alive": 0},
                timeout_s=timeout_s,
            )
        except LlmError:
            return False
        return status == 200

    # ------------------------------------------------------------- generation
    def build_chat_payload(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        keep_alive: str | None = None,
        num_predict: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "think": False,
            "keep_alive": self.keep_alive if keep_alive is None else keep_alive,
            "options": {
                "temperature": float(self.config.temperature),
                "seed": int(self.config.seed),
                "num_ctx": int(self.config.num_ctx),
                "num_predict": int(self.config.num_predict if num_predict is None else num_predict),
                "num_thread": int(self.num_thread),
            },
        }
        return payload

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        timeout_s: float | None = None,
        cancel: Any = None,
        keep_alive: str | None = None,
        num_predict: int | None = None,
    ) -> LlmResponse:
        """Schema-constrained generation with bounded retries and real cancellation."""

        deadline = time.monotonic() + float(self.timeout_s if timeout_s is None else timeout_s)
        retries_used = 0
        max_retries = int(self.config.max_retries)
        last_error: LlmError | None = None
        while True:
            if _cancel_requested(cancel):
                raise LlmError("CANCELLED", "generation cancelled before request")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise LlmError("REQUEST_TIMEOUT", "generation deadline exhausted")
            attempt_started = time.monotonic()
            try:
                response = self._single_chat_request(
                    messages,
                    schema,
                    deadline=deadline,
                    cancel=cancel,
                    keep_alive=keep_alive,
                    num_predict=num_predict,
                )
                response.retries_used = retries_used
                response.wall_latency_s = time.monotonic() - attempt_started
                return response
            except LlmError as exc:
                last_error = exc
                if exc.code == "CANCELLED":
                    raise
                if not exc.retryable or retries_used >= max_retries:
                    raise
                retries_used += 1
                backoff = float(self.config.retry_backoff_s) * retries_used
                if time.monotonic() + backoff >= deadline:
                    raise
                wait_until = time.monotonic() + backoff
                while time.monotonic() < wait_until:
                    if _cancel_requested(cancel):
                        raise LlmError(
                            "CANCELLED", "generation cancelled during retry backoff"
                        ) from None
                    time.sleep(min(0.05, max(0.0, wait_until - time.monotonic())))
        if last_error is not None:
            raise last_error
        raise LlmError("INTERNAL_ERROR", "unreachable generation loop state")

    def _single_chat_request(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        deadline: float,
        cancel: Any,
        keep_alive: str | None,
        num_predict: int | None,
    ) -> LlmResponse:
        payload = self.build_chat_payload(
            messages, schema, keep_alive=keep_alive, num_predict=num_predict
        )
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        handle = _AbortHandle()
        result_holder: dict[str, Any] = {}
        done_event = threading.Event()

        def worker() -> None:
            import http.client

            remaining = max(0.05, deadline - time.monotonic())
            connection = http.client.HTTPConnection(
                self.host,
                self.port,
                timeout=min(float(self.config.http_connect_timeout_s), remaining),
            )
            try:
                connection.connect()
                sock = connection.sock
                handle.attach(connection, sock)
                if sock is not None:
                    sock.settimeout(remaining)
                connection.request(
                    "POST",
                    "/api/chat",
                    body=body_bytes,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                )
                response = connection.getresponse()
                raw = response.read().decode("utf-8", errors="replace")
                status = int(response.status)
                result_holder["status"] = status
                result_holder["body"] = raw
            except TimeoutError as exc:
                result_holder["error"] = LlmError(
                    "REQUEST_TIMEOUT",
                    f"Ollama request timed out: {exc}",
                    details={"elapsed_deadline_s": deadline},
                )
            except (ConnectionError, OSError, http.client.HTTPException) as exc:
                if handle.aborted:
                    result_holder["error"] = LlmError(
                        "CANCELLED", "generation cancelled (socket aborted)"
                    )
                else:
                    result_holder["error"] = LlmError(
                        "NETWORK_ERROR",
                        f"local Ollama HTTP failure: {type(exc).__name__}: {exc}",
                        retryable=True,
                    )
            except Exception as exc:  # noqa: BLE001
                result_holder["error"] = LlmError(
                    "UNEXPECTED_API_RESPONSE",
                    f"unexpected local Ollama client error: {type(exc).__name__}: {exc}",
                )
            finally:
                try:
                    connection.close()
                except Exception:  # noqa: BLE001
                    pass
                done_event.set()

        thread = threading.Thread(target=worker, name="ollama_request_worker", daemon=True)
        thread.start()
        cancelled = False
        timed_out = False
        while not done_event.wait(0.05):
            if _cancel_requested(cancel):
                cancelled = True
                handle.abort()
                break
            if time.monotonic() >= deadline:
                timed_out = True
                handle.abort()
                break
        if cancelled:
            done_event.wait(1.0)
            raise LlmError(
                "CANCELLED",
                "generation cancelled; outstanding request socket aborted and response discarded",
                details={"late_response_discarded": True},
            )
        if timed_out:
            done_event.wait(1.0)
            raise LlmError(
                "REQUEST_TIMEOUT",
                "generation deadline exceeded; request socket aborted and response discarded",
                details={"late_response_discarded": True},
            )
        if _cancel_requested(cancel):
            raise LlmError(
                "CANCELLED",
                "generation cancelled before response acceptance",
                details={"late_response_discarded": True},
            )
        if "error" in result_holder:
            raise result_holder["error"]
        status = int(result_holder.get("status", 0))
        raw = str(result_holder.get("body", ""))
        if status != 200:
            error_message = ""
            try:
                parsed_error = json.loads(raw)
                if isinstance(parsed_error, dict):
                    error_message = str(parsed_error.get("error") or "")
            except json.JSONDecodeError:
                error_message = raw[:300]
            lowered = error_message.lower()
            if "model" in lowered and ("not found" in lowered or "no such" in lowered):
                raise LlmError(
                    "MODEL_UNAVAILABLE",
                    f"Ollama model {self.model!r} unavailable: {error_message}",
                    details={"status": status, "error": error_message},
                )
            retryable = status >= 500
            raise LlmError(
                "HTTP_ERROR" if status < 500 else "SERVER_ERROR",
                f"Ollama /api/chat returned HTTP {status}: {error_message[:300]}",
                retryable=retryable,
                details={"status": status, "error": error_message[:500]},
            )
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                f"Ollama /api/chat returned non-JSON HTTP body: {exc}",
                details={"body_preview": raw[:500]},
            ) from exc
        if not isinstance(parsed, dict):
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                "Ollama /api/chat response is not a JSON object",
            )
        if parsed.get("error"):
            message = str(parsed["error"])
            if "not found" in message.lower():
                raise LlmError(
                    "MODEL_UNAVAILABLE",
                    f"Ollama model {self.model!r} unavailable: {message}",
                    details={"error": message},
                )
            raise LlmError(
                "SERVER_ERROR",
                f"Ollama /api/chat error: {message[:300]}",
                details={"error": message[:500]},
            )
        message = parsed.get("message")
        if not isinstance(message, dict) or "content" not in message:
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                "Ollama /api/chat response missing message.content",
                details={"keys": sorted(parsed.keys())},
            )
        content = message.get("content")
        if not isinstance(content, str):
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                "Ollama /api/chat message.content is not a string",
            )
        if len(content) > int(self.config.max_output_chars):
            raise LlmError(
                "OUTPUT_TOO_LARGE",
                f"model output exceeds {self.config.max_output_chars} characters",
                details={"chars": len(content)},
            )
        done_reason = str(parsed.get("done_reason") or "")
        stats = {
            key: parsed.get(key)
            for key in (
                "total_duration",
                "load_duration",
                "prompt_eval_count",
                "prompt_eval_duration",
                "eval_count",
                "eval_duration",
                "done",
                "done_reason",
                "model",
                "created_at",
            )
            if key in parsed
        }
        if done_reason == "length":
            raise LlmError(
                "TRUNCATED_OUTPUT",
                "model output reached the configured token limit (done_reason=length)",
                details={
                    "content": content,
                    "stats": stats,
                    "truncated": True,
                },
            )
        if not content.strip():
            raise LlmError(
                "INVALID_RESPONSE",
                "model returned empty structured content",
                details={"stats": stats},
            )
        if parsed.get("done") is False:
            raise LlmError(
                "UNEXPECTED_API_RESPONSE",
                "model response indicates incomplete generation (done=false)",
                details={"stats": stats},
            )
        response = LlmResponse(
            content=content,
            model=str(parsed.get("model") or self.model),
            digest=self.expected_digest,
            done_reason=done_reason or "stop",
            load_latency_s=float(parsed.get("load_duration") or 0) * 1e-9,
            prompt_tokens=int(parsed.get("prompt_eval_count") or 0),
            output_tokens=int(parsed.get("eval_count") or 0),
            total_duration_s=float(parsed.get("total_duration") or 0) * 1e-9,
            eval_duration_s=float(parsed.get("eval_duration") or 0) * 1e-9,
            prompt_eval_duration_s=float(parsed.get("prompt_eval_duration") or 0) * 1e-9,
            raw_stats=stats,
        )
        return response


__all__ = [
    "LlmError",
    "LlmResponse",
    "ModelIdentity",
    "OllamaClient",
]
