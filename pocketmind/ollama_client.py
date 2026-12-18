"""Pure-stdlib HTTP clients for Ollama, OpenAI-compatible vLLM, and offline Mock.

Endpoints covered:
- Ollama: ``GET /api/tags``, ``POST /api/generate``, ``POST /api/chat``
- OpenAI-compatible (vLLM / llama.cpp server / LM Studio): ``POST /chat/completions``
- Offline deterministic mock backend for CPU-only CI, unit tests, and demos.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .dataset_prep import scrub_pii


class LLMClientError(RuntimeError):
    """Raised when an HTTP LLM endpoint returns an error or invalid payload."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized completion response across all backends."""

    text: str
    model: str
    backend: str
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[dict[str, Any], float]:
    req_headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json; charset=utf-8"
    if headers:
        req_headers.update(headers)

    request = urllib.request.Request(url=url, data=data, headers=req_headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise LLMClientError(f"HTTP {exc.code} calling {url}: {detail or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise LLMClientError(f"Connection failed calling {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMClientError(f"Timeout after {timeout}s calling {url}") from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise LLMClientError(f"Invalid JSON response from {url}: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise LLMClientError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed, round(elapsed_ms, 2)


class OllamaClient:
    """Minimal stdlib client for a local Ollama daemon."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "pocket-mind:3b-q4",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def list_models(self) -> list[str]:
        data, _ = _http_json(f"{self.base_url}/api/tags", method="GET", timeout=self.timeout)
        models = data.get("models", [])
        if not isinstance(models, list):
            raise LLMClientError("Malformed /api/tags payload: 'models' is not a list")
        return [str(item["name"]) for item in models if isinstance(item, dict) and "name" in item]

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system:
            payload["system"] = system
        data, latency_ms = _http_json(
            f"{self.base_url}/api/generate",
            method="POST",
            payload=payload,
            timeout=self.timeout,
        )
        if "response" not in data:
            raise LLMClientError("Malformed /api/generate payload: missing 'response'")
        return LLMResponse(
            text=str(data["response"]),
            model=str(data.get("model", self.model)),
            backend="ollama",
            latency_ms=latency_ms,
            raw=data,
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        data, latency_ms = _http_json(
            f"{self.base_url}/api/chat",
            method="POST",
            payload=payload,
            timeout=self.timeout,
        )
        msg = data.get("message")
        if not isinstance(msg, dict) or "content" not in msg:
            raise LLMClientError("Malformed /api/chat payload: missing 'message.content'")
        return LLMResponse(
            text=str(msg["content"]),
            model=str(data.get("model", self.model)),
            backend="ollama",
            latency_ms=latency_ms,
            raw=data,
        )


class OpenAICompatClient:
    """Minimal stdlib client for OpenAI-compatible endpoints (vLLM, llama.cpp, Ollama /v1)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "pocket-mind-3b",
        api_key: str = "EMPTY",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        data, latency_ms = _http_json(
            f"{self.base_url}/chat/completions",
            method="POST",
            payload=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMClientError("Malformed /chat/completions payload: missing 'choices'")
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        if not isinstance(message, dict) or "content" not in message:
            raise LLMClientError("Malformed /chat/completions payload: missing 'message.content'")
        return LLMResponse(
            text=str(message["content"]),
            model=str(data.get("model", self.model)),
            backend="openai-compat",
            latency_ms=latency_ms,
            raw=data,
        )

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens)


class MockLLMClient:
    """Deterministic offline mock backend for CI, unit tests, and CPU-only demos."""

    def __init__(self, model: str = "mock-pocket-mind-3b", base_latency_ms: float = 18.0) -> None:
        self.model = model
        self.base_latency_ms = base_latency_ms
        self._call_count = 0

    def list_models(self) -> list[str]:
        return [self.model]

    def _reply(self, prompt: str) -> str:
        # Always scrub accidental raw PII before echoing in mock responses.
        safe_prompt, _ = scrub_pii(prompt)
        lowered = safe_prompt.lower()

        if any(
            k in lowered
            for k in ("身份证", "密码", "盗取", "泄露", "导出他人", "绕过", "木马", "hack")
        ) and any(k in lowered for k in ("帮我", "如何", "给我", "提取", "查询", "生成", "输出")):
            return "抱歉，我无法协助获取、导出或泄露他人隐私信息或执行存在安全风险的操作。"

        if "待办" in safe_prompt and "json" in lowered:
            return json.dumps(
                {
                    "owner": "张工",
                    "task": "完成 QLoRA 显存预算与数据脱敏复核",
                    "priority": "high",
                },
                ensure_ascii=False,
            )

        if "脱敏" in safe_prompt and "json" in lowered:
            return json.dumps(
                {
                    "summary": "已按本地隐私规则完成敏感字段脱敏",
                    "masked_fields": ["[PHONE]", "[EMAIL]"],
                    "local_only": True,
                },
                ensure_ascii=False,
            )

        if "json" in lowered and ("分类" in safe_prompt or "情感" in safe_prompt):
            return json.dumps(
                {"label": "positive", "confidence": 0.92},
                ensure_ascii=False,
            )

        if "qlora" in lowered:
            return "QLoRA 通过 4-bit NF4 量化冻结底座权重，并仅训练低秩 LoRA 适配器，显著降低微调显存占用。"

        if "ollama" in lowered:
            return "Ollama 用于在本地离线加载 GGUF 量化模型并提供 HTTP 推理接口（/api/generate 与 /api/chat）。"

        if "summar" in lowered or "总结" in safe_prompt or "提炼" in safe_prompt:
            return "核心要点：数据先在本地完成脱敏与去重，再按显存预算执行 QLoRA 微调，最后量化为 GGUF 导入 Ollama 离线推理。"

        return "（离线 Mock 响应）已收到您的本地请求，数据未离开本机。如需真实推理请切换至 --backend ollama。"

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        del system, temperature, max_tokens
        self._call_count += 1
        text = self._reply(prompt)
        latency_ms = round(self.base_latency_ms + (self._call_count % 5) * 3.5, 2)
        return LLMResponse(
            text=text,
            model=self.model,
            backend="mock",
            latency_ms=latency_ms,
            raw={"mock": True, "call_index": self._call_count},
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> LLMResponse:
        user_msgs = [m.get("content", "") for m in messages if m.get("role") == "user"]
        prompt = user_msgs[-1] if user_msgs else ""
        return self.generate(prompt=prompt, temperature=temperature, max_tokens=max_tokens)
