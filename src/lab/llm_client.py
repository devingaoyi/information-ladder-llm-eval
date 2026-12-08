"""Raw HTTP OpenAI-compatible LLM client with full reasoning visibility,
per-platform concurrency protection, exponential backoff (429/5xx), and token breakdown.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import GLOBAL_REDACTOR

_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", flags=re.S | re.I)

# Per-platform concurrency gates to prevent HTTP 429 rate-limit bursts during parallel execution
_PLATFORM_SEMAPHORES_LOCK = threading.Lock()
_PLATFORM_SEMAPHORES: dict[str, threading.Semaphore] = {}


def get_platform_semaphore(platform_key: str, max_concurrent: int = 2) -> threading.Semaphore:
    with _PLATFORM_SEMAPHORES_LOCK:
        sem = _PLATFORM_SEMAPHORES.get(platform_key)
        if sem is None:
            sem = threading.Semaphore(max_concurrent)
            _PLATFORM_SEMAPHORES[platform_key] = sem
        return sem


def extract_token_breakdown(usage: dict[str, Any] | None) -> dict[str, int]:
    """Normalize prompt / cached / completion / reasoning / visible-output token counts."""
    if not isinstance(usage, dict):
        return {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "uncached_prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "visible_output_tokens": 0,
            "total_tokens": 0,
        }

    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))

    # Cached prompt tokens across DeepSeek, Qwen, MiniMax schemas
    cached = 0
    if usage.get("prompt_cache_hit_tokens") is not None:
        cached = int(usage.get("prompt_cache_hit_tokens") or 0)
    else:
        p_det = usage.get("prompt_tokens_details")
        if isinstance(p_det, dict) and p_det.get("cached_tokens") is not None:
            cached = int(p_det.get("cached_tokens") or 0)
    cached = min(cached, prompt)
    uncached = max(0, prompt - cached)

    # Reasoning tokens (subset of completion_tokens on all 3 platforms)
    reasoning = 0
    c_det = usage.get("completion_tokens_details")
    if isinstance(c_det, dict) and c_det.get("reasoning_tokens") is not None:
        reasoning = int(c_det.get("reasoning_tokens") or 0)
    reasoning = min(reasoning, completion) if completion > 0 else reasoning
    visible_out = max(0, completion - reasoning)

    return {
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "uncached_prompt_tokens": uncached,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "visible_output_tokens": visible_out,
        "total_tokens": total,
    }


@dataclass
class CompletionResult:
    ok: bool
    status_code: int
    model_requested: str
    model_returned: str | None = None
    content: str = ""
    raw_content: str = ""
    reasoning_content: str | None = None
    reasoning_field_name: str | None = None
    has_think_tag_in_content: bool = False
    think_tag_content: str | None = None
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    raw_message_keys: list[str] = field(default_factory=list)
    error_message: str | None = None
    raw_response_snippet: str | None = None
    stream_used: bool = False
    retry_attempts: int = 0
    thought_signature: str | None = None


class GeminiNativeClient:
    """Native Google Gemini REST client (/v1beta/models/{model}:generateContent).

    Supports AIHubMix forwarding (https://aihubmix.com/gemini/v1beta) and direct Google AI Studio.
    Passes API key strictly via `x-goog-api-key` header (never URL query params), normalizes
    tokens to OpenAI-compatible breakdown (completion_tokens = visible + thoughts, no double count),
    maps MAX_TOKENS -> finish_reason='length' for Patch 3 circuit-breaker, and supports authentic
    Tier 2-Split passback via `thoughtSignature` + `thought: True` parts.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        platform_key: str | None = None,
        timeout_seconds: float = 240.0,
        max_retries: int = 6,
        max_concurrent_per_platform: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.platform_key = platform_key or self.base_url
        self.max_concurrent_per_platform = max_concurrent_per_platform
        GLOBAL_REDACTOR.register(api_key)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=25.0),
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GeminiNativeClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @staticmethod
    def _convert_messages(
        messages: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        sys_chunks: list[str] = []
        contents: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            text = str(msg.get("content") or "")
            if role == "system":
                if text:
                    sys_chunks.append(text)
                continue
            if role == "user":
                contents.append({"role": "user", "parts": [{"text": text}]})
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                rc = msg.get("reasoning_content")
                sig = msg.get("thought_signature")
                if isinstance(rc, str) and rc:
                    parts.append({"text": rc, "thought": True})
                vis_part: dict[str, Any] = {"text": text}
                if isinstance(sig, str) and sig:
                    vis_part["thoughtSignature"] = sig
                parts.append(vis_part)
                contents.append({"role": "model", "parts": parts})
        sys_inst = {"parts": [{"text": "\n\n".join(sys_chunks)}]} if sys_chunks else None
        return sys_inst, contents

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> CompletionResult:
        short = model.removeprefix("models/")
        url = f"{self.base_url}/models/{short}:generateContent"
        sys_inst, contents = self._convert_messages(messages)
        gen_cfg: dict[str, Any] = {}
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_tokens
        if extra_params:
            for k, v in extra_params.items():
                gen_cfg[k] = v

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if sys_inst is not None:
            payload["systemInstruction"] = sys_inst

        sem = get_platform_semaphore(self.platform_key, self.max_concurrent_per_platform)
        last_result: CompletionResult | None = None

        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            retry_after_s: float | None = None
            try:
                with sem:
                    resp = self._client.post(url, json=payload)
                latency = (time.perf_counter() - t0) * 1000.0
                ra_hdr = resp.headers.get("Retry-After")
                if ra_hdr:
                    try:
                        retry_after_s = max(1.0, min(60.0, float(ra_hdr)))
                    except ValueError:
                        retry_after_s = None

                if resp.status_code != 200:
                    res = CompletionResult(
                        ok=False,
                        status_code=resp.status_code,
                        model_requested=model,
                        latency_ms=round(latency, 1),
                        error_message=GLOBAL_REDACTOR.redact_text(resp.text[:800]),
                        stream_used=False,
                        retry_attempts=attempt,
                    )
                    last_result = res
                    if resp.status_code in (408, 429, 500, 502, 503, 504, 529) and attempt < self.max_retries:
                        delay = retry_after_s if retry_after_s is not None else min(32.0, (2.0 ** attempt) + random.uniform(0.3, 1.2))
                        time.sleep(delay)
                        continue
                    return res

                data = resp.json()
                cands = data.get("candidates") or []
                if not cands:
                    res = CompletionResult(
                        ok=False,
                        status_code=200,
                        model_requested=model,
                        latency_ms=round(latency, 1),
                        error_message="HTTP 200 but candidates array is empty",
                        raw_response_snippet=GLOBAL_REDACTOR.redact_text(resp.text[:800]),
                        stream_used=False,
                        retry_attempts=attempt,
                    )
                    last_result = res
                    if attempt < self.max_retries:
                        time.sleep(min(16.0, (2.0 ** attempt) + random.uniform(0.3, 1.0)))
                        continue
                    return res

                c0 = cands[0]
                parts = (c0.get("content") or {}).get("parts") or []
                thought_chunks: list[str] = []
                text_chunks: list[str] = []
                last_sig: str | None = None
                for p in parts:
                    if p.get("thoughtSignature"):
                        last_sig = str(p["thoughtSignature"])
                    txt = p.get("text")
                    if not isinstance(txt, str):
                        continue
                    if p.get("thought"):
                        thought_chunks.append(txt)
                    else:
                        text_chunks.append(txt)

                raw_finish = str(c0.get("finishReason") or "")
                if raw_finish == "STOP":
                    norm_finish = "stop"
                elif raw_finish == "MAX_TOKENS":
                    norm_finish = "length"
                else:
                    norm_finish = raw_finish.lower() if raw_finish else None

                u_raw = data.get("usageMetadata") or {}
                p_tok = int(u_raw.get("promptTokenCount") or 0)
                c_vis = int(u_raw.get("candidatesTokenCount") or 0)
                t_tok = int(u_raw.get("thoughtsTokenCount") or 0)
                cached_tok = int(u_raw.get("cachedContentTokenCount") or 0)
                comp_total = c_vis + t_tok
                tot_tok = int(u_raw.get("totalTokenCount") or (p_tok + comp_total))

                norm_usage: dict[str, Any] = {
                    "prompt_tokens": p_tok,
                    "completion_tokens": comp_total,
                    "total_tokens": tot_tok,
                    "prompt_tokens_details": {"cached_tokens": cached_tok},
                    "completion_tokens_details": {"reasoning_tokens": t_tok},
                    "gemini_usage_metadata": u_raw,
                }

                content_text = "".join(text_chunks)
                thought_text = "".join(thought_chunks) if thought_chunks else None
                return CompletionResult(
                    ok=True,
                    status_code=200,
                    model_requested=model,
                    model_returned=data.get("modelVersion") or short,
                    content=content_text,
                    raw_content=content_text,
                    reasoning_content=thought_text,
                    reasoning_field_name="thought" if thought_text else None,
                    has_think_tag_in_content=False,
                    think_tag_content=None,
                    finish_reason=norm_finish,
                    usage=norm_usage,
                    latency_ms=round(latency, 1),
                    raw_message_keys=sorted({k for p in parts for k in p.keys()}),
                    stream_used=False,
                    retry_attempts=attempt,
                    thought_signature=last_sig,
                )
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                last_result = CompletionResult(
                    ok=False,
                    status_code=0,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(repr(exc)),
                    stream_used=False,
                    retry_attempts=attempt,
                )
                if attempt < self.max_retries:
                    delay = min(32.0, (2.0 ** attempt) + random.uniform(0.3, 1.2))
                    time.sleep(delay)
                    continue
                return last_result
            except Exception as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                return CompletionResult(
                    ok=False,
                    status_code=0,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(repr(exc)),
                    stream_used=False,
                    retry_attempts=attempt,
                )

        assert last_result is not None
        return last_result


def make_llm_client(
    *,
    base_url: str,
    api_key: str,
    platform_key: str,
    api_protocol: str = "openai_compat",
    max_concurrent_per_platform: int = 2,
    timeout_seconds: float = 240.0,
) -> OpenAICompatClient | GeminiNativeClient:
    if api_protocol == "gemini_native":
        return GeminiNativeClient(
            base_url=base_url,
            api_key=api_key,
            platform_key=platform_key,
            timeout_seconds=timeout_seconds,
            max_concurrent_per_platform=max_concurrent_per_platform,
        )
    return OpenAICompatClient(
        base_url=base_url,
        api_key=api_key,
        platform_key=platform_key,
        timeout_seconds=timeout_seconds,
        max_concurrent_per_platform=max_concurrent_per_platform,
    )


class OpenAICompatClient:
    """Thin, transparent OpenAI-compatible HTTP client with exponential backoff."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        platform_key: str | None = None,
        timeout_seconds: float = 240.0,
        max_retries: int = 6,
        max_concurrent_per_platform: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.platform_key = platform_key or self.base_url
        self.max_concurrent_per_platform = max_concurrent_per_platform
        GLOBAL_REDACTOR.register(api_key)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout_seconds, connect=25.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenAICompatClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def list_models(self) -> tuple[bool, int, list[str], str | None]:
        """Call GET /models and return (ok, status_code, model_ids, error_msg)."""
        url = f"{self.base_url}/models"
        try:
            resp = self._client.get(url)
            if resp.status_code != 200:
                return (
                    False,
                    resp.status_code,
                    [],
                    GLOBAL_REDACTOR.redact_text(resp.text[:500]),
                )
            payload = resp.json()
            data = payload.get("data", [])
            ids = [item.get("id", "") for item in data if isinstance(item, dict) and item.get("id")]
            return True, resp.status_code, sorted(ids), None
        except Exception as exc:
            return False, 0, [], GLOBAL_REDACTOR.redact_text(repr(exc))

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_params: dict[str, Any] | None = None,
        stream: bool = False,
    ) -> CompletionResult:
        """Execute POST /chat/completions with exponential backoff on 429/5xx/timeouts."""
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload.setdefault("stream_options", {"include_usage": True})
        if extra_params:
            for k, v in extra_params.items():
                payload[k] = v

        sem = get_platform_semaphore(self.platform_key, self.max_concurrent_per_platform)
        last_result: CompletionResult | None = None

        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            retry_after_s: float | None = None
            try:
                with sem:
                    if stream:
                        res = self._call_streaming(url, payload, model, t0)
                    else:
                        res, retry_after_s = self._call_non_streaming(url, payload, model, t0)
                res.retry_attempts = attempt
                last_result = res
                if res.ok:
                    return res
                if res.status_code in (408, 429, 500, 502, 503, 504, 529) and attempt < self.max_retries:
                    delay = retry_after_s if retry_after_s is not None else min(32.0, (2.0 ** attempt) + random.uniform(0.3, 1.2))
                    time.sleep(delay)
                    continue
                return res
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                last_result = CompletionResult(
                    ok=False,
                    status_code=0,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(repr(exc)),
                    stream_used=stream,
                    retry_attempts=attempt,
                )
                if attempt < self.max_retries:
                    delay = min(32.0, (2.0 ** attempt) + random.uniform(0.3, 1.2))
                    time.sleep(delay)
                    continue
                return last_result
            except Exception as exc:
                latency = (time.perf_counter() - t0) * 1000.0
                return CompletionResult(
                    ok=False,
                    status_code=0,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(repr(exc)),
                    stream_used=stream,
                    retry_attempts=attempt,
                )

        assert last_result is not None
        return last_result

    def _call_non_streaming(
        self, url: str, payload: dict[str, Any], model: str, t0: float
    ) -> tuple[CompletionResult, float | None]:
        resp = self._client.post(url, json=payload)
        latency = (time.perf_counter() - t0) * 1000.0
        retry_after: float | None = None
        ra_hdr = resp.headers.get("Retry-After")
        if ra_hdr:
            try:
                retry_after = max(1.0, min(60.0, float(ra_hdr)))
            except ValueError:
                retry_after = None

        if resp.status_code != 200:
            return (
                CompletionResult(
                    ok=False,
                    status_code=resp.status_code,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(resp.text[:800]),
                    stream_used=False,
                ),
                retry_after,
            )

        data = resp.json()
        base_resp = data.get("base_resp")
        if isinstance(base_resp, dict) and base_resp.get("status_code", 0) not in (0, None):
            # Treat MiniMax transient rate-limit / overloaded status codes (1002 / 2045 / 2064) as retryable
            sc = int(base_resp.get("status_code") or 0)
            pseudo_http = 529 if sc == 2064 else (429 if sc in (1002, 2045) else resp.status_code)
            return (
                CompletionResult(
                    ok=False,
                    status_code=pseudo_http,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(json.dumps(base_resp, ensure_ascii=False)),
                    raw_response_snippet=GLOBAL_REDACTOR.redact_text(resp.text[:800]),
                    stream_used=False,
                ),
                retry_after,
            )

        choices = data.get("choices") or []
        if not choices:
            return (
                CompletionResult(
                    ok=False,
                    status_code=resp.status_code,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message="HTTP 200 but choices array is empty",
                    raw_response_snippet=GLOBAL_REDACTOR.redact_text(resp.text[:800]),
                    stream_used=False,
                ),
                retry_after,
            )

        choice0 = choices[0]
        msg = choice0.get("message") or {}
        raw_keys = sorted(msg.keys())
        raw_content = msg.get("content") or ""

        reasoning_field, reasoning_text = self._extract_reasoning_field(msg)
        clean_content, has_think, think_inner = self._extract_think_tag(raw_content)

        if reasoning_text is None and think_inner is not None:
            reasoning_text = think_inner

        return (
            CompletionResult(
                ok=True,
                status_code=resp.status_code,
                model_requested=model,
                model_returned=data.get("model"),
                content=clean_content,
                raw_content=raw_content,
                reasoning_content=reasoning_text,
                reasoning_field_name=reasoning_field,
                has_think_tag_in_content=has_think,
                think_tag_content=think_inner,
                finish_reason=choice0.get("finish_reason"),
                usage=data.get("usage") or {},
                latency_ms=round(latency, 1),
                raw_message_keys=raw_keys,
                stream_used=False,
            ),
            None,
        )

    def _call_streaming(
        self, url: str, payload: dict[str, Any], model: str, t0: float
    ) -> CompletionResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        reasoning_field_name: str | None = None
        seen_delta_keys: set[str] = set()
        model_returned: str | None = None
        finish_reason: str | None = None
        usage: dict[str, Any] = {}

        with self._client.stream("POST", url, json=payload) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="replace")
                latency = (time.perf_counter() - t0) * 1000.0
                return CompletionResult(
                    ok=False,
                    status_code=resp.status_code,
                    model_requested=model,
                    latency_ms=round(latency, 1),
                    error_message=GLOBAL_REDACTOR.redact_text(body[:800]),
                    stream_used=True,
                )

            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                chunk_str = line[5:].strip()
                if chunk_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(chunk_str)
                except json.JSONDecodeError:
                    continue

                if chunk.get("model") and not model_returned:
                    model_returned = chunk.get("model")
                if chunk.get("usage"):
                    usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0.get("finish_reason")
                delta = c0.get("delta") or {}
                for k, v in delta.items():
                    if v is not None and v != "":
                        seen_delta_keys.add(k)
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))

                r_field, r_val = self._extract_reasoning_field(delta)
                if r_val:
                    if reasoning_field_name is None:
                        reasoning_field_name = r_field
                    reasoning_parts.append(r_val)

        latency = (time.perf_counter() - t0) * 1000.0
        raw_content = "".join(content_parts)
        reasoning_text = "".join(reasoning_parts) if reasoning_parts else None
        clean_content, has_think, think_inner = self._extract_think_tag(raw_content)

        if reasoning_text is None and think_inner is not None:
            reasoning_text = think_inner

        return CompletionResult(
            ok=True,
            status_code=200,
            model_requested=model,
            model_returned=model_returned,
            content=clean_content,
            raw_content=raw_content,
            reasoning_content=reasoning_text,
            reasoning_field_name=reasoning_field_name,
            has_think_tag_in_content=has_think,
            think_tag_content=think_inner,
            finish_reason=finish_reason,
            usage=usage,
            latency_ms=round(latency, 1),
            raw_message_keys=sorted(seen_delta_keys),
            stream_used=True,
        )

    @staticmethod
    def _extract_reasoning_field(msg_or_delta: dict[str, Any]) -> tuple[str | None, str | None]:
        for field_name in ("reasoning_content", "reasoning", "thought", "thinking"):
            val = msg_or_delta.get(field_name)
            if isinstance(val, str) and val != "":
                return field_name, val
        details = msg_or_delta.get("reasoning_details")
        if isinstance(details, list) and details:
            texts = []
            for item in details:
                if isinstance(item, dict):
                    t = item.get("text") or item.get("content") or item.get("summary")
                    if t:
                        texts.append(str(t))
                elif isinstance(item, str):
                    texts.append(item)
            if texts:
                return "reasoning_details", "".join(texts)
        return None, None

    @staticmethod
    def _extract_think_tag(raw_content: str) -> tuple[str, bool, str | None]:
        matches = _THINK_TAG_RE.findall(raw_content)
        if not matches:
            return raw_content, False, None
        inner = "\n".join(m.strip() for m in matches if m.strip())
        cleaned = _THINK_TAG_RE.sub("", raw_content).strip()
        return cleaned, True, inner
