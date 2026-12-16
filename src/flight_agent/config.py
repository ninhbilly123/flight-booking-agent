"""LLM configuration, FIT-AI client factory, retry helpers, and deterministic MockChatModel.

Supports:
- Primary live provider: HCMUS FIT-AI OpenAI-compatible API (`Qwen-27B`) configured via `.env`.
- Resilient handling of Qwen `<think>...</think>` / `reasoning_content` and nginx `502/504/429` errors.
- Offline `ScriptedMockChatModel` compatible with both `bind_tools()` (scratch loop) and
  LangChain 1.x `create_agent()`.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)

# Transient status codes & error substrings observed on FIT-AI nginx proxy
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_TRANSIENT_KEYWORDS = (
    "502 bad gateway",
    "504 gateway time-out",
    "504 gateway timeout",
    "503 service unavailable",
    "429",
    "rate limit",
    "timed out",
    "timeout",
    "connection error",
    "temporarily unavailable",
)


class TokenUsage(BaseModel):
    """Normalized token accounting for a single LLM call or aggregated run."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated=self.estimated or other.estimated,
        )


@dataclass(frozen=True)
class LLMSettings:
    """Runtime settings loaded from environment / `.env`."""

    api_key: str
    base_url: str = "https://codex.fosta.app/v1"
    model: str = "gpt-6-luna"
    timeout_seconds: float = 120.0
    max_retries: int = 4
    temperature: float | None = 0.0
    # Reference pricing (USD per 1M tokens) used by BudgetTracker for cost estimation
    input_cost_per_1m_usd: float = 0.50
    output_cost_per_1m_usd: float = 2.00

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True, require_key: bool = True) -> LLMSettings:
        """Load settings from `.env` and environment variables."""
        if load_dotenv_file:
            load_dotenv(override=False)

        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("FITAI_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or ""
        )
        if require_key and not api_key:
            raise ValueError(
                "Missing LLM_API_KEY (or FITAI_API_KEY / OPENAI_API_KEY). "
                "Copy .env.example to .env and set your API key, or run with --mock."
            )

        base_url = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("FITAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://codex.fosta.app/v1"
        )
        temp_raw = os.getenv("LLM_TEMPERATURE", "0.0").strip()
        temperature = None if temp_raw.lower() in {"", "none", "null"} else float(temp_raw)

        return cls(
            api_key=api_key,
            base_url=base_url,
            model=os.getenv("SE373_MODEL", "gpt-6-luna"),
            timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "4")),
            temperature=temperature,
        )

    def estimate_cost_usd(self, usage: TokenUsage) -> float:
        """Estimate USD cost from token usage."""
        in_cost = (usage.input_tokens / 1_000_000) * self.input_cost_per_1m_usd
        out_cost = (usage.output_tokens / 1_000_000) * self.output_cost_per_1m_usd
        return round(in_cost + out_cost, 6)


def estimate_tokens_from_text(text: str) -> int:
    """Fast heuristic token estimator (~4 chars per token) when usage metadata is absent."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: Sequence[BaseMessage]) -> int:
    """Estimate prompt token count across a sequence of LangChain messages."""
    total = 0
    for msg in messages:
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        total += estimate_tokens_from_text(content) + 4
        tool_calls = getattr(msg, "tool_calls", None)
        if tool_calls:
            total += estimate_tokens_from_text(str(tool_calls))
    return total


def extract_reasoning_and_clean(message: AIMessage | str) -> tuple[str | None, str]:
    """Separate reasoning (`<think>`, `reasoning_content`, OpenAI reasoning blocks) from visible text."""
    reasoning_parts: list[str] = []
    text_parts: list[str] = []

    if isinstance(message, AIMessage):
        extra_reasoning = message.additional_kwargs.get("reasoning_content")
        if extra_reasoning:
            reasoning_parts.append(str(extra_reasoning).strip())

        content = message.content
        if isinstance(content, str):
            text_parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, str):
                    text_parts.append(block)
                elif isinstance(block, dict):
                    btype = block.get("type")
                    if btype in {"text", "output_text"} and block.get("text"):
                        text_parts.append(str(block["text"]))
                    elif btype == "reasoning":
                        for item in block.get("summary") or []:
                            if isinstance(item, dict) and item.get("text"):
                                reasoning_parts.append(str(item["text"]).strip())
                        for item in block.get("content") or []:
                            if isinstance(item, dict) and item.get("text"):
                                reasoning_parts.append(str(item["text"]).strip())
                    # Skip function_call / tool_use / encrypted blobs from visible text
        else:
            text_parts.append(str(content))
    else:
        text_parts.append(message)

    raw_text = "\n".join(part for part in text_parts if part)
    for match in _THINK_BLOCK_RE.finditer(raw_text):
        thought = match.group(1).strip()
        if thought:
            reasoning_parts.append(thought)

    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    reasoning = "\n\n".join(p for p in reasoning_parts if p) or None
    return reasoning, cleaned


def extract_usage(
    message: AIMessage,
    *,
    prompt_messages: Sequence[BaseMessage] | None = None,
) -> TokenUsage:
    """Extract normalized `TokenUsage` from an `AIMessage`, falling back cleanly if omitted."""
    meta = getattr(message, "usage_metadata", None)
    if isinstance(meta, dict) and (meta.get("input_tokens") or meta.get("output_tokens")):
        inp = int(meta.get("input_tokens", 0))
        out = int(meta.get("output_tokens", 0))
        tot = int(meta.get("total_tokens", inp + out))
        return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=tot, estimated=False)

    resp_meta = getattr(message, "response_metadata", None) or {}
    token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
    if isinstance(token_usage, dict):
        inp = int(token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)))
        out = int(token_usage.get("completion_tokens", token_usage.get("output_tokens", 0)))
        tot = int(token_usage.get("total_tokens", inp + out))
        if inp or out or tot:
            return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=tot, estimated=False)

    # Heuristic fallback when an endpoint omits usage metadata
    inp = estimate_messages_tokens(prompt_messages) if prompt_messages else 0
    content_str = message.content if isinstance(message.content, str) else str(message.content)
    out = estimate_tokens_from_text(content_str)
    if getattr(message, "tool_calls", None):
        out += estimate_tokens_from_text(str(message.tool_calls))
    return TokenUsage(input_tokens=inp, output_tokens=out, total_tokens=inp + out, estimated=True)


def is_transient_llm_error(exc: Exception) -> bool:
    """Detect retryable FIT-AI proxy / rate-limit errors (502, 503, 504, 429, timeouts)."""
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and status_code in _TRANSIENT_STATUS_CODES:
        return True
    response = getattr(exc, "response", None)
    if response is not None:
        resp_status = getattr(response, "status_code", None)
        if isinstance(resp_status, int) and resp_status in _TRANSIENT_STATUS_CODES:
            return True
    msg = str(exc).lower()
    return any(keyword in msg for keyword in _TRANSIENT_KEYWORDS)


def invoke_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 4,
    base_delay_seconds: float = 2.0,
    max_delay_seconds: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute an LLM call with exponential backoff on transient proxy/rate-limit errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not is_transient_llm_error(exc):
                raise
            delay = min(max_delay_seconds, base_delay_seconds * (2**attempt))
            sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


class ScriptedMockChatModel(BaseChatModel):
    """Deterministic offline ChatModel for unit tests and `--mock` demos.

    Supports either:
    - A fixed queue of `AIMessage` responses (`responses`), or
    - A dynamic callback `handler(messages) -> AIMessage` that inspects observations.

    Compatible with `bind_tools()` (scratch loop) and LangChain 1.x `create_agent()`.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "mock-qwen-27b"
    responses: list[AIMessage] = Field(default_factory=list)
    handler: Callable[[list[BaseMessage]], AIMessage] | None = None
    bound_tools: list[Any] = Field(default_factory=list)
    _state: dict[str, Any] = PrivateAttr(
        default_factory=lambda: {"call_index": 0, "recorded_calls": []}
    )

    @property
    def _llm_type(self) -> str:
        return "scripted-mock-chat-model"

    @property
    def call_count(self) -> int:
        return int(self._state["call_index"])

    @property
    def recorded_calls(self) -> list[list[BaseMessage]]:
        return list(self._state["recorded_calls"])

    def reset(self) -> None:
        self._state["call_index"] = 0
        self._state["recorded_calls"].clear()

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, BaseMessage]:
        """Return a shallow copy sharing call state so both scratch and create_agent track calls."""
        clone = self.model_copy(update={"bound_tools": list(tools)})
        clone._state = self._state
        return clone

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._state["recorded_calls"].append(list(messages))
        idx = int(self._state["call_index"])
        self._state["call_index"] = idx + 1

        if self.handler is not None:
            reply = self.handler(messages)
        elif idx < len(self.responses):
            reply = self.responses[idx]
        else:
            reply = AIMessage(content="[Mock] Không còn phản hồi nào trong kịch bản.")

        # Ensure realistic growing usage_metadata to verify O(N^2) token accumulation
        if not getattr(reply, "usage_metadata", None):
            prompt_tokens = estimate_messages_tokens(messages) + len(self.bound_tools) * 35
            out_text = reply.content if isinstance(reply.content, str) else str(reply.content)
            completion_tokens = estimate_tokens_from_text(out_text) + estimate_tokens_from_text(
                str(getattr(reply, "tool_calls", ""))
            )
            reply = reply.model_copy(
                update={
                    "usage_metadata": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": max(1, completion_tokens),
                        "total_tokens": prompt_tokens + max(1, completion_tokens),
                    }
                }
            )

        return ChatResult(generations=[ChatGeneration(message=reply)])


def create_chat_model(
    settings: LLMSettings | None = None,
    *,
    mock: bool = False,
    mock_responses: Sequence[AIMessage] | None = None,
    mock_handler: Callable[[list[BaseMessage]], AIMessage] | None = None,
) -> BaseChatModel:
    """Create either a `ScriptedMockChatModel` or a live OpenAI-compatible `ChatOpenAI` instance."""
    if mock:
        return ScriptedMockChatModel(
            responses=list(mock_responses or []),
            handler=mock_handler,
        )

    cfg = settings or LLMSettings.from_env(require_key=True)
    kwargs: dict[str, Any] = {
        "model": cfg.model,
        "api_key": cfg.api_key,
        "base_url": cfg.base_url,
        "timeout": cfg.timeout_seconds,
        "max_retries": cfg.max_retries,
    }
    if cfg.temperature is not None:
        kwargs["temperature"] = cfg.temperature
    return ChatOpenAI(**kwargs)
