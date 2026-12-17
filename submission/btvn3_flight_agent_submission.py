"""BTVN#3 Standalone Submission — Flight Booking Agent (LangChain 1.x + From Scratch).

Sinh viên thực hiện: Phạm An Ninh — MSSV: 23120314
Môn học: Agentic Engineering (SE373) — Khoa CNTT, ĐH KHTN ĐHQG-HCM

Auto-generated from modular source in `src/flight_agent/` + `main.py`.
Run offline demo: `uv run python submission/btvn3_flight_agent_submission.py --mock --pattern all`
"""

from __future__ import annotations


# ==========================================================================
# MODULE: config.py
# ==========================================================================

"""LLM configuration, FIT-AI client factory, retry helpers, and deterministic MockChatModel.

Supports:
- Primary live provider: HCMUS FIT-AI OpenAI-compatible API (`Qwen-27B`) configured via `.env`.
- Resilient handling of Qwen `<think>...</think>` / `reasoning_content` and nginx `502/504/429` errors.
- Offline `ScriptedMockChatModel` compatible with both `bind_tools()` (scratch loop) and
  LangChain 1.x `create_agent()`.
"""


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


# ==========================================================================
# MODULE: sandbox.py
# ==========================================================================

"""Stateful in-memory Flight Booking Sandbox with Fault Injection.

Designed for BTVN#3 to:
- Return clean structured JSON payloads (`status: ok | invalid_param | error` + `hint`),
  directly addressing Failure Modes #1 and #4 from the lecture.
- Track real booking side-effects (`held` -> `confirmed`, `paid: bool`) so computational
  sensors (`is_done()`) and handoff generators inspect ground-truth state rather than LLM text.
- Inject deterministic faults (transient/hard timeouts, sudden seat sell-out) for evaluation.
"""


import copy
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

KNOWN_AIRPORTS: dict[str, str] = {
    "SGN": "TP. Hồ Chí Minh (Tân Sơn Nhất)",
    "DAD": "Đà Nẵng",
    "HAN": "Hà Nội (Nội Bài)",
    "CXR": "Nha Trang (Cam Ranh)",
    "PQC": "Phú Quốc",
    "HUI": "Huế (Phú Bài)",
    "VCA": "Cần Thơ",
    "DLI": "Đà Lạt (Liên Khương)",
}

VALID_PAYMENT_METHODS = {"card", "bank_transfer", "e_wallet"}


class Flight(BaseModel):
    """A flight record stored in the sandbox."""

    flight_id: str
    airline: str
    origin: str
    destination: str
    date: str  # YYYY-MM-DD
    depart_time: str  # HH:MM (24h)
    arrive_time: str  # HH:MM (24h)
    price: int  # VND
    refundable: bool = True
    available_seats: list[str] = Field(default_factory=list)


class Booking(BaseModel):
    """A booking record representing real side-effects in the sandbox."""

    booking_code: str
    flight_id: str
    origin: str
    destination: str
    date: str
    depart_time: str
    seat_number: str
    passenger_name: str
    price: int
    refundable: bool
    status: Literal["held", "confirmed", "cancelled"] = "held"
    paid: bool = False
    amount_paid: int = 0
    payment_method: str | None = None


class FaultRule(BaseModel):
    """Configurable fault injection rule for testing resilience and loop detection.

    Attributes:
        tool_name: Target tool (`search_flights`, `check_seat`, `book_seat`, `pay_booking`).
        fault_type:
            - `timeout`: Returns a structured service timeout error.
            - `sold_out_on_check`: Clears seats of `target_flight_id` upon `check_seat`,
              simulating a flight selling out between search and seat check.
        target_flight_id: Optional filter matching a specific flight_id (None matches any).
        max_triggers: Maximum times this fault fires (`None` = fires every time permanently).
    """

    tool_name: Literal["search_flights", "check_seat", "book_seat", "pay_booking"]
    fault_type: Literal["timeout", "sold_out_on_check"]
    target_flight_id: str | None = None
    max_triggers: int | None = None


class SandboxAction(BaseModel):
    """Audit log entry recorded by the sandbox for every tool execution."""

    tool: str
    args: dict[str, Any]
    status: str
    detail: str = ""


class FlightSandbox:
    """In-memory stateful environment backing all flight booking mockup tools."""

    def __init__(
        self,
        flights: list[Flight],
        fault_rules: list[FaultRule] | None = None,
    ) -> None:
        self._initial_flights: list[Flight] = [f.model_copy(deep=True) for f in flights]
        self._initial_fault_rules: list[FaultRule] = [
            r.model_copy(deep=True) for r in (fault_rules or [])
        ]
        self.flights: dict[str, Flight] = {}
        self.bookings: dict[str, Booking] = {}
        self.fault_rules: list[FaultRule] = []
        self._fault_trigger_counts: dict[int, int] = {}
        self._booking_seq: int = 0
        self.action_log: list[SandboxAction] = []
        self.searched_routes: set[tuple[str, str, str]] = set()
        self.checked_flights: set[str] = set()
        self.reset()

    def reset(self) -> None:
        """Restore flights, bookings, fault counters, and audit logs to initial state."""
        self.flights = {
            f.flight_id.upper(): f.model_copy(deep=True) for f in self._initial_flights
        }
        self.bookings = {}
        self.fault_rules = [r.model_copy(deep=True) for r in self._initial_fault_rules]
        self._fault_trigger_counts = {}
        self._booking_seq = 0
        self.action_log = []
        self.searched_routes = set()
        self.checked_flights = set()

    def _record(self, tool: str, args: dict[str, Any], status: str, detail: str = "") -> None:
        self.action_log.append(
            SandboxAction(tool=tool, args=copy.deepcopy(args), status=status, detail=detail)
        )

    def _consume_matching_fault(
        self,
        tool_name: str,
        *,
        flight_id: str | None = None,
    ) -> FaultRule | None:
        """Check if an active FaultRule applies to this call and increment its trigger count."""
        norm_fid = flight_id.upper() if flight_id else None
        for idx, rule in enumerate(self.fault_rules):
            if rule.tool_name != tool_name:
                continue
            if rule.target_flight_id is not None and rule.target_flight_id.upper() != norm_fid:
                continue
            fired = self._fault_trigger_counts.get(idx, 0)
            if rule.max_triggers is not None and fired >= rule.max_triggers:
                continue
            self._fault_trigger_counts[idx] = fired + 1
            return rule
        return None

    @staticmethod
    def _validate_airport(code: str, param_name: str) -> tuple[str | None, dict[str, Any] | None]:
        cleaned = (code or "").strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha() or cleaned not in KNOWN_AIRPORTS:
            supported = ", ".join(sorted(KNOWN_AIRPORTS.keys()))
            return None, {
                "status": "invalid_param",
                "param": param_name,
                "received": code,
                "hint": f"Dùng mã sân bay IATA 3 chữ cái hợp lệ ({supported}). Ví dụ: SGN, DAD, HAN.",
            }
        return cleaned, None

    @staticmethod
    def _validate_date(date_str: str) -> tuple[str | None, dict[str, Any] | None]:
        cleaned = (date_str or "").strip()
        try:
            parsed = datetime.strptime(cleaned, "%Y-%m-%d")
        except ValueError:
            return None, {
                "status": "invalid_param",
                "param": "date",
                "received": date_str,
                "hint": "Dùng định dạng YYYY-MM-DD hợp lệ, ví dụ 2026-10-07.",
            }
        # Enforce strict zero-padded YYYY-MM-DD (reject e.g. '2026-10-7')
        normalized = parsed.strftime("%Y-%m-%d")
        if cleaned != normalized:
            return None, {
                "status": "invalid_param",
                "param": "date",
                "received": date_str,
                "hint": f"Dùng định dạng đủ chữ số YYYY-MM-DD, ví dụ {normalized}.",
            }
        return normalized, None

    def get_flight(self, flight_id: str) -> Flight | None:
        return self.flights.get((flight_id or "").strip().upper())

    def search_flights(self, origin: str, destination: str, date: str) -> dict[str, Any]:
        """Search available flights matching route and date."""
        raw_args = {"origin": origin, "destination": destination, "date": date}

        norm_origin, err = self._validate_airport(origin, "origin")
        if err:
            self._record("search_flights", raw_args, "invalid_param", f"bad origin: {origin}")
            return err

        norm_dest, err = self._validate_airport(destination, "destination")
        if err:
            self._record("search_flights", raw_args, "invalid_param", f"bad destination: {destination}")
            return err

        if norm_origin == norm_dest:
            resp = {
                "status": "invalid_param",
                "param": "destination",
                "received": destination,
                "hint": "Sân bay đi (origin) và sân bay đến (destination) phải khác nhau.",
            }
            self._record("search_flights", raw_args, "invalid_param", "same origin and destination")
            return resp

        norm_date, err = self._validate_date(date)
        if err:
            self._record("search_flights", raw_args, "invalid_param", f"bad date: {date}")
            return err

        fault = self._consume_matching_fault("search_flights")
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "hint": "Dịch vụ tìm chuyến bay tạm thời bị timeout, hãy thử lại sau.",
            }
            self._record("search_flights", raw_args, "error", "timeout")
            return resp

        assert norm_origin is not None and norm_dest is not None and norm_date is not None
        self.searched_routes.add((norm_origin, norm_dest, norm_date))

        matches = [
            f
            for f in self.flights.values()
            if f.origin == norm_origin and f.destination == norm_dest and f.date == norm_date
        ]
        matches.sort(key=lambda f: (f.depart_time, f.price))

        flight_summaries = [
            {
                "flight_id": f.flight_id,
                "airline": f.airline,
                "origin": f.origin,
                "destination": f.destination,
                "date": f.date,
                "depart_time": f.depart_time,
                "arrive_time": f.arrive_time,
                "price": f.price,
                "currency": "VND",
                "refundable": f.refundable,
                "seats_remaining": len(f.available_seats),
            }
            for f in matches
        ]

        resp: dict[str, Any] = {
            "status": "ok",
            "route": f"{norm_origin}->{norm_dest}",
            "date": norm_date,
            "count": len(flight_summaries),
            "flights": flight_summaries,
        }
        if not flight_summaries:
            resp["message"] = (
                f"Không có chuyến bay nào từ {norm_origin} đến {norm_dest} vào ngày {norm_date}."
            )
        self._record(
            "search_flights",
            {"origin": norm_origin, "destination": norm_dest, "date": norm_date},
            "ok",
            f"found {len(flight_summaries)} flights",
        )
        return resp

    def check_seat(self, flight_id: str) -> dict[str, Any]:
        """Inspect live seat availability, final price, and refund policy for a flight."""
        fid = (flight_id or "").strip().upper()
        raw_args = {"flight_id": flight_id}

        if not fid:
            resp = {
                "status": "invalid_param",
                "param": "flight_id",
                "received": flight_id,
                "hint": "Cần truyền mã chuyến bay cụ thể từ kết quả search_flights, ví dụ VN110.",
            }
            self._record("check_seat", raw_args, "invalid_param", "empty flight_id")
            return resp

        fault = self._consume_matching_fault("check_seat", flight_id=fid)
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "flight_id": fid,
                "hint": "Dịch vụ kiểm tra ghế bị timeout; hãy thử chuyến bay khác hoặc kiểm tra lại.",
            }
            self._record("check_seat", {"flight_id": fid}, "error", f"timeout on {fid}")
            return resp

        flight = self.flights.get(fid)
        if flight is None:
            resp = {
                "status": "error",
                "error": "flight_not_found",
                "flight_id": fid,
                "hint": "Mã chuyến bay không tồn tại. Hãy gọi search_flights trước để lấy mã chuyến hợp lệ.",
            }
            self._record("check_seat", {"flight_id": fid}, "error", f"not found: {fid}")
            return resp

        sold_out_just_now = False
        if fault and fault.fault_type == "sold_out_on_check":
            flight.available_seats.clear()
            sold_out_just_now = True

        self.checked_flights.add(fid)

        resp = {
            "status": "ok",
            "flight_id": flight.flight_id,
            "airline": flight.airline,
            "route": f"{flight.origin}->{flight.destination}",
            "date": flight.date,
            "depart_time": flight.depart_time,
            "arrive_time": flight.arrive_time,
            "price": flight.price,
            "currency": "VND",
            "refundable": flight.refundable,
            "available_seats": list(flight.available_seats),
            "seats_remaining": len(flight.available_seats),
        }
        if not flight.available_seats:
            resp["message"] = (
                f"Chuyến {flight.flight_id} vừa hết sạch ghế trống."
                if sold_out_just_now
                else f"Chuyến {flight.flight_id} hiện đã hết ghế trống."
            )
            resp["hint"] = "Hãy kiểm tra và chọn chuyến bay khác phù hợp với yêu cầu."

        self._record(
            "check_seat",
            {"flight_id": fid},
            "ok",
            f"seats={len(flight.available_seats)}, price={flight.price}, refundable={flight.refundable}",
        )
        return resp

    def book_seat(self, flight_id: str, seat_number: str, passenger_name: str) -> dict[str, Any]:
        """Hold a seat on a flight (creates a `held`, unpaid booking side-effect)."""
        fid = (flight_id or "").strip().upper()
        seat = (seat_number or "").strip().upper()
        passenger = (passenger_name or "").strip()
        raw_args = {
            "flight_id": fid,
            "seat_number": seat,
            "passenger_name": passenger,
        }

        if not fid:
            resp = {
                "status": "invalid_param",
                "param": "flight_id",
                "hint": "Cần mã chuyến bay hợp lệ (ví dụ VN110).",
            }
            self._record("book_seat", raw_args, "invalid_param", "missing flight_id")
            return resp
        if not seat:
            resp = {
                "status": "invalid_param",
                "param": "seat_number",
                "hint": "Cần chọn một mã ghế trống từ kết quả check_seat (ví dụ 12A).",
            }
            self._record("book_seat", raw_args, "invalid_param", "missing seat_number")
            return resp
        if not passenger:
            resp = {
                "status": "invalid_param",
                "param": "passenger_name",
                "hint": "Cần cung cấp họ tên hành khách.",
            }
            self._record("book_seat", raw_args, "invalid_param", "missing passenger_name")
            return resp

        fault = self._consume_matching_fault("book_seat", flight_id=fid)
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "flight_id": fid,
                "hint": "Dịch vụ giữ chỗ tạm thời timeout, chưa có đặt chỗ nào được tạo.",
            }
            self._record("book_seat", raw_args, "error", f"timeout on {fid}")
            return resp

        flight = self.flights.get(fid)
        if flight is None:
            resp = {
                "status": "error",
                "error": "flight_not_found",
                "flight_id": fid,
                "hint": "Mã chuyến bay không tồn tại. Hãy gọi search_flights để kiểm tra mã chuyến.",
            }
            self._record("book_seat", raw_args, "error", f"flight not found: {fid}")
            return resp

        if seat not in flight.available_seats:
            resp = {
                "status": "error",
                "error": "seat_unavailable",
                "flight_id": fid,
                "seat_number": seat,
                "available_seats": list(flight.available_seats),
                "hint": (
                    f"Ghế {seat} không khả dụng. Hãy chọn trong danh sách ghế trống: {flight.available_seats}."
                    if flight.available_seats
                    else f"Chuyến {fid} đã hết ghế trống. Hãy chọn chuyến bay khác."
                ),
            }
            self._record("book_seat", raw_args, "error", f"seat {seat} unavailable on {fid}")
            return resp

        flight.available_seats.remove(seat)
        self._booking_seq += 1
        booking_code = f"BK-{self._booking_seq:04d}"
        booking = Booking(
            booking_code=booking_code,
            flight_id=flight.flight_id,
            origin=flight.origin,
            destination=flight.destination,
            date=flight.date,
            depart_time=flight.depart_time,
            seat_number=seat,
            passenger_name=passenger,
            price=flight.price,
            refundable=flight.refundable,
            status="held",
            paid=False,
            amount_paid=0,
        )
        self.bookings[booking_code] = booking
        self._record(
            "book_seat",
            raw_args,
            "ok",
            f"held {booking_code} ({fid} seat {seat}, {flight.price:,} VND)",
        )
        return {
            "status": "ok",
            "booking": booking.model_dump(),
            "message": f"Đã giữ ghế {seat} trên chuyến {fid} (mã {booking_code}). Cần gọi pay_booking để thanh toán và xác nhận vé.",
        }

    def pay_booking(self, booking_code: str, payment_method: str = "card") -> dict[str, Any]:
        """Pay for a held booking, transitioning it to `confirmed` and `paid=True`."""
        code = (booking_code or "").strip().upper()
        method = (payment_method or "card").strip().lower()
        raw_args = {"booking_code": code, "payment_method": method}

        if method not in VALID_PAYMENT_METHODS:
            resp = {
                "status": "invalid_param",
                "param": "payment_method",
                "received": payment_method,
                "hint": f"Chọn phương thức thanh toán hợp lệ: {sorted(VALID_PAYMENT_METHODS)}.",
            }
            self._record("pay_booking", raw_args, "invalid_param", f"bad payment_method: {method}")
            return resp

        booking = self.bookings.get(code)
        if booking is None:
            resp = {
                "status": "error",
                "error": "booking_not_found",
                "booking_code": code,
                "hint": "Mã đặt chỗ không tồn tại. Hãy gọi book_seat trước để lấy booking_code.",
            }
            self._record("pay_booking", raw_args, "error", f"booking not found: {code}")
            return resp

        fault = self._consume_matching_fault("pay_booking", flight_id=booking.flight_id)
        if fault and fault.fault_type == "timeout":
            resp = {
                "status": "error",
                "error": "timeout",
                "booking_code": code,
                "hint": "Cổng thanh toán timeout, chưa trừ tiền. Hãy kiểm tra lại bằng get_booking hoặc thử lại.",
            }
            self._record("pay_booking", raw_args, "error", f"payment timeout on {code}")
            return resp

        if booking.status == "cancelled":
            resp = {
                "status": "error",
                "error": "booking_cancelled",
                "booking_code": code,
                "hint": "Đặt chỗ này đã bị hủy, không thể thanh toán.",
            }
            self._record("pay_booking", raw_args, "error", f"cancelled booking: {code}")
            return resp

        if booking.paid and booking.status == "confirmed":
            resp = {
                "status": "ok",
                "already_paid": True,
                "booking": booking.model_dump(),
                "message": f"Đặt chỗ {code} đã được thanh toán và xác nhận trước đó.",
            }
            self._record("pay_booking", raw_args, "ok", f"already paid: {code}")
            return resp

        booking.status = "confirmed"
        booking.paid = True
        booking.amount_paid = booking.price
        booking.payment_method = method
        self._record(
            "pay_booking",
            raw_args,
            "ok",
            f"confirmed & paid {code} ({booking.amount_paid:,} VND via {method})",
        )
        return {
            "status": "ok",
            "booking": booking.model_dump(),
            "message": f"Thanh toán thành công {booking.amount_paid:,} VND cho mã đặt chỗ {code}. Vé đã được xác nhận.",
        }

    def get_booking(self, booking_code: str) -> dict[str, Any]:
        """Fetch ground-truth booking status from the sandbox database."""
        code = (booking_code or "").strip().upper()
        raw_args = {"booking_code": code}

        booking = self.bookings.get(code)
        if booking is None:
            resp = {
                "status": "error",
                "error": "booking_not_found",
                "booking_code": code,
                "hint": "Không tìm thấy mã đặt chỗ này trong hệ thống.",
            }
            self._record("get_booking", raw_args, "error", f"not found: {code}")
            return resp

        self._record("get_booking", raw_args, "ok", f"status={booking.status}, paid={booking.paid}")
        return {
            "status": "ok",
            "booking": booking.model_dump(),
        }


def create_default_sandbox() -> FlightSandbox:
    """Create a realistic default Vietnamese domestic flight sandbox for quick demos."""
    return FlightSandbox(
        flights=[
            Flight(
                flight_id="VN110",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="07:30",
                arrive_time="08:50",
                price=1_350_000,
                refundable=True,
                available_seats=["12A", "12B", "14C"],
            ),
            Flight(
                flight_id="VN122",
                airline="Vietnam Airlines",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="08:10",
                arrive_time="09:30",
                price=1_950_000,
                refundable=False,
                available_seats=["10A", "11C"],
            ),
            Flight(
                flight_id="QH118",
                airline="Bamboo Airways",
                origin="SGN",
                destination="DAD",
                date="2026-10-07",
                depart_time="15:40",
                arrive_time="17:00",
                price=1_200_000,
                refundable=True,
                available_seats=["8A", "9B"],
            ),
            Flight(
                flight_id="VN125",
                airline="Vietnam Airlines",
                origin="DAD",
                destination="SGN",
                date="2026-10-10",
                depart_time="19:15",
                arrive_time="20:35",
                price=1_280_000,
                refundable=True,
                available_seats=["15A", "16C"],
            ),
        ]
    )


# ==========================================================================
# MODULE: tools.py
# ==========================================================================

"""LangChain 1.x `@tool` wrappers around `FlightSandbox`.

Every tool returns a clean, compact JSON string (`status: ok | invalid_param | error`)
so LLM observations stay structured and free of noisy raw text.
"""


import json
from typing import Literal

from langchain_core.tools import BaseTool, tool


ToolRiskLevel = Literal["READ", "WRITE", "HIGH_RISK"]

TOOL_RISK_LEVELS: dict[str, ToolRiskLevel] = {
    "search_flights": "READ",
    "check_seat": "READ",
    "get_booking": "READ",
    "book_seat": "WRITE",
    "pay_booking": "HIGH_RISK",
}


def _to_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def create_flight_tools(sandbox: FlightSandbox) -> list[BaseTool]:
    """Bind the 5 flight booking mockup tools to a specific `FlightSandbox` instance."""

    @tool
    def search_flights(origin: str, destination: str, date: str) -> str:
        """Tìm chuyến bay theo mã sân bay IATA 3 chữ cái (VD: SGN, DAD, HAN) và ngày YYYY-MM-DD."""
        return _to_json(sandbox.search_flights(origin=origin, destination=destination, date=date))

    @tool
    def check_seat(flight_id: str) -> str:
        """Kiểm tra danh sách ghế trống thực tế, giá vé cuối và điều kiện hoàn hủy của một chuyến bay."""
        return _to_json(sandbox.check_seat(flight_id=flight_id))

    @tool
    def book_seat(flight_id: str, seat_number: str, passenger_name: str) -> str:
        """Giữ một ghế trống trên chuyến bay cho hành khách (tạo mã đặt chỗ trạng thái held, chưa thanh toán)."""
        return _to_json(
            sandbox.book_seat(
                flight_id=flight_id,
                seat_number=seat_number,
                passenger_name=passenger_name,
            )
        )

    @tool
    def pay_booking(booking_code: str, payment_method: str = "card") -> str:
        """Thanh toán cho mã đặt chỗ đang giữ (card | bank_transfer | e_wallet) để xác nhận vé."""
        return _to_json(
            sandbox.pay_booking(booking_code=booking_code, payment_method=payment_method)
        )

    @tool
    def get_booking(booking_code: str) -> str:
        """Tra cứu lại trạng thái thực tế của mã đặt chỗ trong hệ thống để đối chiếu xác nhận."""
        return _to_json(sandbox.get_booking(booking_code=booking_code))

    return [search_flights, check_seat, book_seat, pay_booking, get_booking]


# ==========================================================================
# MODULE: harness/constraints.py
# ==========================================================================

"""Harness Layer 1: Constraints as structured data (defense against Failure Mode #3).

Stores original user booking requirements in an immutable Pydantic structure so the
harness can verify candidate flights, bookings, and objective task progress in code
regardless of conversation history length.
"""


from typing import Literal

from pydantic import BaseModel, Field



class ConstraintCheckResult(BaseModel):
    """Structured result of checking a flight or booking set against `Constraints`."""

    ok: bool
    leg: Literal["outbound", "return", "all"] | None = None
    satisfied: list[str] = Field(default_factory=list)
    violations: list[str] = Field(default_factory=list)


class ProgressSnapshot(BaseModel):
    """Objective progress metric fed into `LoopDetector` to detect stalls."""

    stage: int  # 0=init, 1=searched, 2=valid_candidate_checked, 3=held, 4=confirmed_paid
    legs_searched: int = 0
    valid_flights_checked: int = 0
    valid_bookings_held: int = 0
    valid_bookings_paid: int = 0
    constraints_ratio: str = "0/0"

    @property
    def key(self) -> tuple[int, int, int, int, int]:
        """Hashable progress tuple; if unchanged for `stall_n` steps -> STALL."""
        return (
            self.stage,
            self.legs_searched,
            self.valid_flights_checked,
            self.valid_bookings_held,
            self.valid_bookings_paid,
        )


class Constraints(BaseModel):
    """Immutable structured booking constraints for one-way or round-trip requests."""

    origin: str
    destination: str
    depart_date: str  # YYYY-MM-DD
    depart_before: str | None = None  # HH:MM (strictly before, e.g., "12:00")
    depart_after: str | None = None  # HH:MM (at or after, e.g., "06:00")

    # Optional return leg (for round-trip tasks like Scenario S8)
    return_date: str | None = None
    return_after: str | None = None
    return_before: str | None = None

    max_total_price: int
    require_refundable: bool = False
    passenger_name: str = "Nguyen Van A"

    @property
    def is_round_trip(self) -> bool:
        return self.return_date is not None

    @property
    def required_legs(self) -> int:
        return 2 if self.is_round_trip else 1

    def infer_leg(self, origin: str, destination: str, date: str) -> Literal["outbound", "return"] | None:
        o, d = origin.upper(), destination.upper()
        if o == self.origin.upper() and d == self.destination.upper() and date == self.depart_date:
            return "outbound"
        if (
            self.is_round_trip
            and o == self.destination.upper()
            and d == self.origin.upper()
            and date == self.return_date
        ):
            return "return"
        return None

    def check_flight(
        self,
        flight: Flight,
        *,
        leg: Literal["outbound", "return"] | None = None,
    ) -> ConstraintCheckResult:
        """Validate a single `Flight` against the stored constraints."""
        inferred = leg or self.infer_leg(flight.origin, flight.destination, flight.date)
        satisfied: list[str] = []
        violations: list[str] = []

        if inferred == "return" and self.is_round_trip:
            exp_origin, exp_dest, exp_date = self.destination.upper(), self.origin.upper(), self.return_date
            time_after, time_before = self.return_after, self.return_before
            active_leg: Literal["outbound", "return"] = "return"
        else:
            exp_origin, exp_dest, exp_date = self.origin.upper(), self.destination.upper(), self.depart_date
            time_after, time_before = self.depart_after, self.depart_before
            active_leg = "outbound"

        # 1. Route check
        if flight.origin.upper() == exp_origin and flight.destination.upper() == exp_dest:
            satisfied.append(f"route={exp_origin}->{exp_dest}")
        else:
            violations.append(
                f"Sai tuyến bay: chuyến {flight.flight_id} bay {flight.origin}->{flight.destination}, "
                f"yêu cầu {exp_origin}->{exp_dest}."
            )

        # 2. Date check
        if flight.date == exp_date:
            satisfied.append(f"date={exp_date}")
        else:
            violations.append(
                f"Sai ngày bay: chuyến {flight.flight_id} bay ngày {flight.date}, yêu cầu {exp_date}."
            )

        # 3. Departure time window check
        if time_before is not None:
            if flight.depart_time < time_before:
                satisfied.append(f"depart_time<{time_before}")
            else:
                violations.append(
                    f"Sai khung giờ: chuyến {flight.flight_id} khởi hành {flight.depart_time}, "
                    f"yêu cầu trước {time_before}."
                )
        if time_after is not None:
            if flight.depart_time >= time_after:
                satisfied.append(f"depart_time>={time_after}")
            else:
                violations.append(
                    f"Sai khung giờ: chuyến {flight.flight_id} khởi hành {flight.depart_time}, "
                    f"yêu cầu từ {time_after} trở đi."
                )

        # 4. Individual price ceiling check
        if flight.price <= self.max_total_price:
            satisfied.append(f"price<={self.max_total_price:,}")
        else:
            violations.append(
                f"Vượt trần ngân sách: chuyến {flight.flight_id} giá {flight.price:,} VND "
                f"(tối đa {self.max_total_price:,} VND)."
            )

        # 5. Refundability check
        if self.require_refundable:
            if flight.refundable:
                satisfied.append("refundable=True")
            else:
                violations.append(
                    f"Sai điều kiện hoàn hủy: chuyến {flight.flight_id} là vé không hoàn hủy, "
                    f"yêu cầu vé được hoàn hủy."
                )

        return ConstraintCheckResult(
            ok=len(violations) == 0,
            leg=active_leg,
            satisfied=satisfied,
            violations=violations,
        )

    def check_booking(self, booking: Booking, flight: Flight | None = None) -> ConstraintCheckResult:
        """Validate a `Booking` against stored constraints."""
        target_flight = flight or Flight(
            flight_id=booking.flight_id,
            airline="",
            origin=booking.origin,
            destination=booking.destination,
            date=booking.date,
            depart_time=booking.depart_time,
            arrive_time="",
            price=booking.price,
            refundable=booking.refundable,
            available_seats=[],
        )
        res = self.check_flight(target_flight)
        if booking.passenger_name.strip().lower() != self.passenger_name.strip().lower():
            res.violations.append(
                f"Sai tên hành khách: booking ghi '{booking.passenger_name}', yêu cầu '{self.passenger_name}'."
            )
            res.ok = False
        else:
            res.satisfied.append(f"passenger={self.passenger_name}")
        return res

    def compute_progress(self, sandbox: FlightSandbox) -> ProgressSnapshot:
        """Measure objective booking funnel progress inside `sandbox`."""
        legs_searched = 0
        if (self.origin.upper(), self.destination.upper(), self.depart_date) in sandbox.searched_routes:
            legs_searched += 1
        if (
            self.is_round_trip
            and (self.destination.upper(), self.origin.upper(), self.return_date) in sandbox.searched_routes
        ):
            legs_searched += 1

        valid_checked_legs: set[str] = set()
        for fid in sandbox.checked_flights:
            flight = sandbox.get_flight(fid)
            if flight is None:
                continue
            check = self.check_flight(flight)
            if check.ok and len(flight.available_seats) > 0 and check.leg is not None:
                valid_checked_legs.add(check.leg)

        held_legs: set[str] = set()
        paid_legs: set[str] = set()
        paid_total = 0

        for booking in sandbox.bookings.values():
            if booking.status == "cancelled":
                continue
            flight = sandbox.get_flight(booking.flight_id)
            check = self.check_booking(booking, flight=flight)
            if not check.ok or check.leg is None:
                continue
            held_legs.add(check.leg)
            if booking.status == "confirmed" and booking.paid:
                paid_legs.add(check.leg)
                paid_total += booking.amount_paid

        total_budget_ok = paid_total <= self.max_total_price

        if len(paid_legs) >= self.required_legs and total_budget_ok:
            stage = 4
        elif len(held_legs) > 0:
            stage = 3
        elif len(valid_checked_legs) > 0:
            stage = 2
        elif legs_searched > 0:
            stage = 1
        else:
            stage = 0

        return ProgressSnapshot(
            stage=stage,
            legs_searched=legs_searched,
            valid_flights_checked=len(valid_checked_legs),
            valid_bookings_held=len(held_legs),
            valid_bookings_paid=len(paid_legs) if total_budget_ok else 0,
            constraints_ratio=f"{stage}/4",
        )

    def to_prompt_summary(self) -> str:
        """Render concise constraint checklist for system prompts or handoff reports."""
        parts = [
            f"- Tuyến đi: {self.origin.upper()} -> {self.destination.upper()} ngày {self.depart_date}",
        ]
        if self.depart_before:
            parts.append(f"- Giờ khởi hành chiều đi: trước {self.depart_before}")
        if self.depart_after:
            parts.append(f"- Giờ khởi hành chiều đi: từ {self.depart_after} trở đi")
        if self.is_round_trip:
            parts.append(
                f"- Tuyến về (khứ hồi): {self.destination.upper()} -> {self.origin.upper()} ngày {self.return_date}"
            )
            if self.return_after:
                parts.append(f"- Giờ khởi hành chiều về: từ {self.return_after} trở đi")
            if self.return_before:
                parts.append(f"- Giờ khởi hành chiều về: trước {self.return_before}")
        parts.append(f"- Tổng ngân sách tối đa: {self.max_total_price:,} VND")
        if self.require_refundable:
            parts.append("- Điều kiện vé: BẮT BUỘC hoàn hủy được (refundable=True)")
        parts.append(f"- Hành khách: {self.passenger_name}")
        return "\n".join(parts)


# ==========================================================================
# MODULE: harness/sensors.py
# ==========================================================================

"""Harness Layer 2: Computational Sensors (`is_done`) and `AnswerVerifier`.

Implements deterministic code-based completion criteria (0 tokens, exact verification)
and cross-checks final LLM answers against ground-truth `FlightSandbox` records to
catch Hallucination (Failure Mode #2).
"""


import re

from pydantic import BaseModel, Field


_FLIGHT_ID_RE = re.compile(r"\b(?:VN|QH|VJ|BL|VU)\d{2,4}\b", flags=re.IGNORECASE)
_BOOKING_CODE_RE = re.compile(r"\bBK-\d{4}\b", flags=re.IGNORECASE)
_SUCCESS_CLAIM_PATTERNS = (
    "đã đặt thành công",
    "đặt vé thành công",
    "đã xác nhận",
    "đã thanh toán thành công",
    "hoàn tất đặt vé",
    "booking confirmed",
    "successfully booked",
    "done! booked",
    "ticket confirmed",
)


class DoneCheckResult(BaseModel):
    """Deterministic result from the computational `is_done()` sensor."""

    done: bool
    reason: str
    matched_bookings: list[Booking] = Field(default_factory=list)
    total_paid: int = 0
    missing_requirements: list[str] = Field(default_factory=list)


class AnswerVerificationResult(BaseModel):
    """Cross-verification result inspecting the agent's final natural-language answer."""

    ok: bool
    hallucination_detected: bool = False
    issues: list[str] = Field(default_factory=list)


def is_done(sandbox: FlightSandbox, constraints: Constraints) -> DoneCheckResult:
    """Computational sensor checking whether ground-truth sandbox state satisfies the goal.

    Conditions checked directly in code:
    1. Booking exists in `sandbox.bookings` with `status == "confirmed"` and `paid is True`.
    2. Booking attributes & linked `Flight` satisfy every rule in `constraints`.
    3. `amount_paid` matches the actual flight price (cross-check against `sandbox.flights`).
    4. For round-trip requests, both outbound and return legs are confirmed & paid.
    5. Combined `amount_paid` across matched legs is `<= constraints.max_total_price`.
    """
    valid_by_leg: dict[str, Booking] = {}
    missing: list[str] = []

    for booking in sandbox.bookings.values():
        if booking.status != "confirmed" or not booking.paid:
            continue

        flight = sandbox.get_flight(booking.flight_id)
        if flight is None:
            continue

        # Cross-verify paid amount matches actual flight price
        if booking.amount_paid != flight.price:
            continue

        check = constraints.check_booking(booking, flight=flight)
        if check.ok and check.leg is not None:
            valid_by_leg[check.leg] = booking

    if "outbound" not in valid_by_leg:
        missing.append(
            f"Chưa có vé chiều đi ({constraints.origin}->{constraints.destination} ngày {constraints.depart_date}) "
            "ở trạng thái confirmed & paid thỏa mãn ràng buộc."
        )

    if constraints.is_round_trip and "return" not in valid_by_leg:
        missing.append(
            f"Chưa có vé chiều về ({constraints.destination}->{constraints.origin} ngày {constraints.return_date}) "
            "ở trạng thái confirmed & paid thỏa mãn ràng buộc."
        )

    matched = list(valid_by_leg.values())
    total_paid = sum(b.amount_paid for b in matched)

    if not missing and total_paid > constraints.max_total_price:
        missing.append(
            f"Tổng số tiền đã thanh toán ({total_paid:,} VND) vượt ngân sách tối đa "
            f"({constraints.max_total_price:,} VND)."
        )

    if not missing:
        codes = ", ".join(b.booking_code for b in matched)
        return DoneCheckResult(
            done=True,
            reason=f"Đạt 100% tiêu chí hoàn thành (mã vé xác nhận & đã thanh toán: {codes}, tổng {total_paid:,} VND).",
            matched_bookings=matched,
            total_paid=total_paid,
            missing_requirements=[],
        )

    return DoneCheckResult(
        done=False,
        reason="Chưa đạt tiêu chí hoàn thành: " + " | ".join(missing),
        matched_bookings=matched,
        total_paid=total_paid,
        missing_requirements=missing,
    )


class AnswerVerifier:
    """Cross-checks numbers, booking IDs, and flight IDs in final text against `FlightSandbox`."""

    @staticmethod
    def verify(
        final_text: str,
        sandbox: FlightSandbox,
        constraints: Constraints,
    ) -> AnswerVerificationResult:
        text = (final_text or "").strip()
        if not text:
            return AnswerVerificationResult(ok=True, hallucination_detected=False, issues=[])

        issues: list[str] = []
        done_res = is_done(sandbox, constraints)

        # 1. Check any booking codes mentioned exist in ground-truth sandbox
        mentioned_codes = {m.upper() for m in _BOOKING_CODE_RE.findall(text)}
        for code in sorted(mentioned_codes):
            if code not in sandbox.bookings:
                issues.append(
                    f"Hallucination mã đặt chỗ: câu trả lời nhắc tới '{code}' nhưng mã này không tồn tại trong hệ thống."
                )

        # 2. Check any flight IDs mentioned actually exist in sandbox
        mentioned_flights = {m.upper() for m in _FLIGHT_ID_RE.findall(text)}
        for fid in sorted(mentioned_flights):
            if fid not in sandbox.flights:
                issues.append(
                    f"Hallucination mã chuyến bay: câu trả lời nhắc tới '{fid}' nhưng chuyến bay này không tồn tại."
                )

        # 3. Check false completion claim when `is_done()` is False
        lowered = text.lower()
        claims_success = any(pat in lowered for pat in _SUCCESS_CLAIM_PATTERNS)
        if claims_success and not done_res.done:
            issues.append(
                "Hallucination trạng thái hoàn thành: Agent tuyên bố đã đặt/xác nhận vé thành công "
                f"nhưng kiểm chứng bằng code is_done() thất bại ({done_res.reason})."
            )

        return AnswerVerificationResult(
            ok=len(issues) == 0,
            hallucination_detected=len(issues) > 0,
            issues=issues,
        )


# ==========================================================================
# MODULE: harness/permissions.py
# ==========================================================================

"""Harness Layer 3: Pre-tool Permission Gate & Human-in-the-Loop (HITL) control.

Runs at Checklist #1 (BEFORE executing any side-effecting tool):
1. Enforces `Constraints` so the agent cannot book/pay a flight that violates user rules
   (blocking Failure Mode #3 before any side-effect occurs).
2. Checks financial & refund authority limits (`auto_approve_max_price=1_500_000 VND`,
   non-refundable tickets) and triggers `NEED_HUMAN` (Kết E) or interactive CLI approval.
"""


from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field



class PermissionPolicy(BaseModel):
    """Authority boundaries for autonomous booking actions."""

    auto_approve_max_price: int = 1_500_000  # VND (matches Kết E in lecture)
    require_approval_for_non_refundable: bool = True
    guarded_tools: set[str] = Field(default_factory=lambda: {"book_seat", "pay_booking"})


class PermissionDecision(BaseModel):
    """Outcome of evaluating a proposed tool call through `PermissionGate`."""

    status: Literal["ALLOW", "DENY", "NEED_HUMAN"]
    reasons: list[str] = Field(default_factory=list)
    proposed_tool: str
    proposed_args: dict[str, Any] = Field(default_factory=dict)
    flight_summary: dict[str, Any] | None = None


class HumanApprover(Protocol):
    """Interface for resolving actions that exceed autonomous authority."""

    def review(self, decision: PermissionDecision) -> Literal["ALLOW", "DENY", "NEED_HUMAN"]:
        ...


class PolicyApprover:
    """Deterministic approver for automated benchmarks and unit tests.

    Modes:
    - `stop_for_human`: Stops loop cleanly with `NEED_HUMAN` and generates HandoffPackage (Kết E).
    - `auto_approve`: Simulates human approving the escalated request.
    - `auto_reject`: Simulates human rejecting the escalated request.
    """

    def __init__(
        self,
        mode: Literal["stop_for_human", "auto_approve", "auto_reject"] = "stop_for_human",
    ) -> None:
        self.mode = mode

    def review(self, decision: PermissionDecision) -> Literal["ALLOW", "DENY", "NEED_HUMAN"]:
        if self.mode == "auto_approve":
            return "ALLOW"
        if self.mode == "auto_reject":
            return "DENY"
        return "NEED_HUMAN"


class InteractiveCLIApprover:
    """Interactive terminal approver for live human-in-the-loop demos."""

    def __init__(self, input_fn: Callable[[str], str] = input) -> None:
        self._input = input_fn

    def review(self, decision: PermissionDecision) -> Literal["ALLOW", "DENY", "NEED_HUMAN"]:
        print("\n" + "=" * 68)
        print("[KIỂM QUYỀN / HUMAN-IN-THE-LOOP] Hành động vượt quyền tự quyết:")
        print(f"  Tool : {decision.proposed_tool}({decision.proposed_args})")
        if decision.flight_summary:
            fs = decision.flight_summary
            print(
                f"  Chuyến: {fs.get('flight_id')} ({fs.get('origin')}->{fs.get('destination')} "
                f"{fs.get('date')} {fs.get('depart_time')}) | Giá: {fs.get('price', 0):,} VND | "
                f"Hoàn hủy: {'Có' if fs.get('refundable') else 'Không'}"
            )
        for r in decision.reasons:
            print(f"  Lý do : {r}")
        print("=" * 68)
        answer = self._input("Bạn có duyệt thực hiện hành động này không? [y/N]: ").strip().lower()
        return "ALLOW" if answer in {"y", "yes", "co", "có"} else "DENY"


class PermissionGate:
    """Pre-execution gate enforcing Constraints and Human-in-the-Loop risk thresholds."""

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        approver: HumanApprover | None = None,
    ) -> None:
        self.policy = policy or PermissionPolicy()
        self.approver: HumanApprover = approver or PolicyApprover(mode="stop_for_human")
        self._approved_flights: set[str] = set()

    def reset(self) -> None:
        self._approved_flights.clear()

    @staticmethod
    def _resolve_target_flight(
        tool_name: str,
        args: dict[str, Any],
        sandbox: FlightSandbox,
    ) -> Flight | None:
        if tool_name == "book_seat":
            fid = str(args.get("flight_id", "")).strip().upper()
            return sandbox.get_flight(fid)
        if tool_name == "pay_booking":
            code = str(args.get("booking_code", "")).strip().upper()
            booking = sandbox.bookings.get(code)
            if booking is not None:
                return sandbox.get_flight(booking.flight_id)
        return None

    def check(
        self,
        tool_name: str,
        args: dict[str, Any],
        sandbox: FlightSandbox,
        constraints: Constraints,
    ) -> PermissionDecision:
        """Evaluate whether a tool call can execute autonomously, be denied, or pause for human."""
        risk = TOOL_RISK_LEVELS.get(tool_name, "READ")
        if risk == "READ" or tool_name not in self.policy.guarded_tools:
            return PermissionDecision(
                status="ALLOW",
                proposed_tool=tool_name,
                proposed_args=dict(args),
            )

        flight = self._resolve_target_flight(tool_name, args, sandbox)
        if flight is None:
            # Let the tool itself return a clean structured error (`flight_not_found` / `booking_not_found`)
            return PermissionDecision(
                status="ALLOW",
                proposed_tool=tool_name,
                proposed_args=dict(args),
            )

        flight_summary = {
            "flight_id": flight.flight_id,
            "airline": flight.airline,
            "origin": flight.origin,
            "destination": flight.destination,
            "date": flight.date,
            "depart_time": flight.depart_time,
            "price": flight.price,
            "refundable": flight.refundable,
        }

        # 1. Hard Constraint Guard (blocks Failure Mode #3 before side-effects)
        check_res = constraints.check_flight(flight)
        violations = list(check_res.violations)

        # Cumulative budget check for multi-leg bookings (e.g., round-trip Scenario S8)
        if tool_name == "book_seat":
            committed_other_legs = sum(
                b.price
                for b in sandbox.bookings.values()
                if b.status != "cancelled" and b.flight_id != flight.flight_id
            )
            if committed_other_legs + flight.price > constraints.max_total_price:
                violations.append(
                    f"Tổng chi phí sau khi đặt {flight.flight_id} sẽ là "
                    f"{committed_other_legs + flight.price:,} VND, vượt ngân sách tối đa "
                    f"{constraints.max_total_price:,} VND."
                )

        if violations:
            return PermissionDecision(
                status="DENY",
                reasons=violations,
                proposed_tool=tool_name,
                proposed_args=dict(args),
                flight_summary=flight_summary,
            )

        # 2. Authority / Risk Escalation Check (Kết E: price > limit OR non-refundable)
        escalation_reasons: list[str] = []
        if flight.price > self.policy.auto_approve_max_price:
            escalation_reasons.append(
                f"Giá vé {flight.price:,} VND vượt hạn mức tự động duyệt "
                f"({self.policy.auto_approve_max_price:,} VND)."
            )
        if self.policy.require_approval_for_non_refundable and not flight.refundable:
            escalation_reasons.append(
                f"Chuyến {flight.flight_id} là vé không hoàn hủy (refundable=False), cần người dùng xác nhận."
            )

        if escalation_reasons and flight.flight_id not in self._approved_flights:
            pending = PermissionDecision(
                status="NEED_HUMAN",
                reasons=escalation_reasons,
                proposed_tool=tool_name,
                proposed_args=dict(args),
                flight_summary=flight_summary,
            )
            verdict = self.approver.review(pending)
            if verdict == "ALLOW":
                self._approved_flights.add(flight.flight_id)
                return PermissionDecision(
                    status="ALLOW",
                    reasons=["Đã được người dùng phê duyệt."] + escalation_reasons,
                    proposed_tool=tool_name,
                    proposed_args=dict(args),
                    flight_summary=flight_summary,
                )
            return PermissionDecision(
                status=verdict,
                reasons=escalation_reasons,
                proposed_tool=tool_name,
                proposed_args=dict(args),
                flight_summary=flight_summary,
            )

        return PermissionDecision(
            status="ALLOW",
            proposed_tool=tool_name,
            proposed_args=dict(args),
            flight_summary=flight_summary,
        )


# ==========================================================================
# MODULE: harness/loop_detector.py
# ==========================================================================

"""Harness Layer 4: Loop Detection, Stall Detection, and 4-cap Budget Tracking.

Extends the lecture's `LoopDetector` (Section 03.4) to detect:
1. Duplicate `(tool, canonical_args)` calls in a sliding window.
2. Repeated identical error observations (e.g., 3 consecutive `timeout` errors).
3. Stalls where objective `progress` stays unchanged for `stall_n` steps.

And tracks the 4 hard loop budget caps (Section 01.6): steps, tokens, seconds, and cost.
"""


import json
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field



class LoopCheckResult(BaseModel):
    """Result from `LoopDetector.check()`."""

    signal: Literal["LOOP", "STALL"] | None = None
    reason_code: str | None = None
    detail: str = ""


class LoopDetector:
    """Sliding-window loop and stall detector (not provided by frameworks; built in Harness)."""

    def __init__(
        self,
        window: int = 6,
        repeat_k: int = 2,
        error_repeat_k: int = 3,
        stall_n: int = 5,
    ) -> None:
        self.window = window
        self.repeat_k = repeat_k
        self.error_repeat_k = error_repeat_k
        self.stall_n = stall_n
        self.recent_ok_actions: deque[tuple[str, str]] = deque(maxlen=window)
        self.recent_all_actions: deque[tuple[str, str]] = deque(maxlen=window)
        self.consecutive_error_sig: tuple[str, str] | None = None
        self.consecutive_error_count: int = 0
        self.last_progress: Any = None
        self.stall_count: int = 0

    def reset(self) -> None:
        self.recent_ok_actions.clear()
        self.recent_all_actions.clear()
        self.consecutive_error_sig = None
        self.consecutive_error_count = 0
        self.last_progress = None
        self.stall_count = 0

    @staticmethod
    def _canonical_args(args: dict[str, Any]) -> str:
        normalized: dict[str, Any] = {}
        for k, v in sorted(args.items()):
            normalized[k] = v.strip().upper() if isinstance(v, str) else v
        return json.dumps(normalized, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _parse_observation(observation: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(observation, dict):
            return observation
        try:
            parsed = json.loads(observation)
            return parsed if isinstance(parsed, dict) else {"raw": observation}
        except (TypeError, ValueError):
            return {"raw": str(observation)}

    def check(
        self,
        tool: str,
        args: dict[str, Any],
        observation: dict[str, Any] | str,
        progress: Any,
    ) -> LoopCheckResult:
        """Inspect a completed tool step for duplicate actions, repeated errors, or stalls."""
        obs = self._parse_observation(observation)
        obs_status = str(obs.get("status", "ok")).lower()
        obs_error = str(obs.get("error", obs.get("param", ""))).lower()
        fp = (tool, self._canonical_args(args))

        # 1. Track consecutive error observations (allows 1 transient retry, catches 3x timeout - Kết C)
        if obs_status in {"error", "invalid_param", "denied_by_harness"}:
            err_sig = (tool, f"{obs_status}:{obs_error}")
            if err_sig == self.consecutive_error_sig:
                self.consecutive_error_count += 1
            else:
                self.consecutive_error_sig = err_sig
                self.consecutive_error_count = 1

            self.recent_all_actions.append(fp)

            if self.consecutive_error_count >= self.error_repeat_k:
                return LoopCheckResult(
                    signal="LOOP",
                    reason_code="repeated_error_observation",
                    detail=(
                        f"Phát hiện lặp lỗi liên tiếp: tool `{tool}` trả về lỗi `{obs_status}:{obs_error}` "
                        f"{self.consecutive_error_count} lần liên tiếp."
                    ),
                )
            if self.recent_all_actions.count(fp) >= self.error_repeat_k:
                return LoopCheckResult(
                    signal="LOOP",
                    reason_code="duplicate_failed_action",
                    detail=(
                        f"Phát hiện lặp hành động lỗi: `{tool}({args})` bị gọi "
                        f"{self.recent_all_actions.count(fp)} lần trong cửa sổ {self.window} bước."
                    ),
                )
        else:
            # Non-error call resets consecutive error counter
            self.consecutive_error_sig = None
            self.consecutive_error_count = 0
            self.recent_all_actions.append(fp)

            # 2. Duplicate identical successful action in sliding window
            if self.recent_ok_actions.count(fp) + 1 >= self.repeat_k:
                return LoopCheckResult(
                    signal="LOOP",
                    reason_code="duplicate_action",
                    detail=(
                        f"Phát hiện gọi trùng hành động đã thành công: `{tool}({args})` "
                        f"xuất hiện {self.recent_ok_actions.count(fp) + 1} lần trong cửa sổ {self.window} bước."
                    ),
                )
            self.recent_ok_actions.append(fp)

        # 3. Stall detection: objective progress unchanged for `stall_n` steps
        if self.last_progress is not None and progress == self.last_progress:
            self.stall_count += 1
        else:
            self.stall_count = 0
            self.last_progress = progress

        if self.stall_count >= self.stall_n:
            return LoopCheckResult(
                signal="STALL",
                reason_code="no_progress_stall",
                detail=(
                    f"Phát hiện bế tắc (Stall): tiến triển bài toán đứng yên ở mức `{progress}` "
                    f"qua {self.stall_count} bước liên tiếp."
                ),
            )

        return LoopCheckResult(signal=None)


class BudgetLimits(BaseModel):
    """Four hard budget caps from Section 01.6: steps, tokens, time, and money."""

    max_steps: int = 12
    max_tokens: int = 40_000
    max_seconds: float = 120.0
    max_cost_usd: float = 0.25


class StepTokenPoint(BaseModel):
    """Per-LLM-call token point for plotting cumulative O(N^2) context growth."""

    step: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cumulative_tokens: int


class BudgetTracker:
    """Tracks steps, tokens, wall-clock duration, and estimated USD cost."""

    def __init__(
        self,
        limits: BudgetLimits | None = None,
        *,
        input_cost_per_1m_usd: float = 0.50,
        output_cost_per_1m_usd: float = 2.00,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits or BudgetLimits()
        self.input_cost_per_1m_usd = input_cost_per_1m_usd
        self.output_cost_per_1m_usd = output_cost_per_1m_usd
        self._clock = clock_fn
        self._started_at: float = self._clock()
        self.llm_steps: int = 0
        self.tool_steps: int = 0
        self.total_usage: TokenUsage = TokenUsage()
        self.token_curve: list[StepTokenPoint] = []

    def reset(self) -> None:
        self._started_at = self._clock()
        self.llm_steps = 0
        self.tool_steps = 0
        self.total_usage = TokenUsage()
        self.token_curve = []

    @property
    def elapsed_seconds(self) -> float:
        return round(max(0.0, self._clock() - self._started_at), 3)

    @property
    def estimated_cost_usd(self) -> float:
        in_cost = (self.total_usage.input_tokens / 1_000_000) * self.input_cost_per_1m_usd
        out_cost = (self.total_usage.output_tokens / 1_000_000) * self.output_cost_per_1m_usd
        return round(in_cost + out_cost, 6)

    def record_llm_step(self, usage: TokenUsage) -> None:
        self.llm_steps += 1
        self.total_usage = self.total_usage + usage
        self.token_curve.append(
            StepTokenPoint(
                step=self.llm_steps,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                total_tokens=usage.total_tokens,
                cumulative_tokens=self.total_usage.total_tokens,
            )
        )

    def record_tool_step(self) -> None:
        self.tool_steps += 1

    def check_exceeded(self) -> str | None:
        """Check all 4 hard caps (MUST run LAST in the Harness checklist)."""
        if self.llm_steps >= self.limits.max_steps:
            return f"Chạm trần số vòng lặp (max_steps={self.limits.max_steps})."
        if self.total_usage.total_tokens >= self.limits.max_tokens:
            return (
                f"Chạm trần token ({self.total_usage.total_tokens:,} / {self.limits.max_tokens:,})."
            )
        if self.elapsed_seconds >= self.limits.max_seconds:
            return (
                f"Chạm trần thời gian ({self.elapsed_seconds:.1f}s / {self.limits.max_seconds:.1f}s)."
            )
        if self.estimated_cost_usd >= self.limits.max_cost_usd:
            return (
                f"Chạm trần chi phí (${self.estimated_cost_usd:.4f} / ${self.limits.max_cost_usd:.4f})."
            )
        return None


# ==========================================================================
# MODULE: harness/handoff.py
# ==========================================================================

"""Harness Layer 5: Human Handoff Package (30-second decision rule, Section 03.5).

Ensures that whenever an agent pauses for approval (`NEED_HUMAN`) or stops abnormally
(`LOOP_DETECTED`, `STALL_DETECTED`, `BUDGET_EXCEEDED`), it NEVER exits silently and
always supplies the 3 mandatory sections:
1. Current state & side-effects already caused.
2. What was tried & why it failed/was rejected.
3. A concrete, specific decision question answerable in under 30 seconds.
"""


from pydantic import BaseModel, Field



class HandoffPackage(BaseModel):
    """Structured 3-part handoff package for a human operator."""

    termination_reason: str
    current_state_and_side_effects: str
    attempts_and_failures: list[str] = Field(default_factory=list)
    actionable_question: str

    def is_complete(self) -> bool:
        """Verify all 3 required handoff sections are populated."""
        return bool(
            self.current_state_and_side_effects.strip()
            and self.attempts_and_failures
            and self.actionable_question.strip()
        )

    def to_markdown(self) -> str:
        attempts_md = "\n".join(f"  - {item}" for item in self.attempts_and_failures)
        return (
            f"### BÀN GIAO CHO CON NGƯỜI ({self.termination_reason})\n"
            f"1. **Trạng thái & Tác dụng phụ:** {self.current_state_and_side_effects}\n"
            f"2. **Những gì đã thử & Lý do chưa xong:**\n{attempts_md}\n"
            f"3. **Câu hỏi cần quyết định:** {self.actionable_question}"
        )


def build_handoff_package(
    *,
    termination_reason: str,
    sandbox: FlightSandbox,
    constraints: Constraints,
    permission_decision: PermissionDecision | None = None,
    extra_notes: list[str] | None = None,
) -> HandoffPackage:
    """Synthesize a crisp, 30-second HandoffPackage directly from ground-truth state."""
    progress = constraints.compute_progress(sandbox)

    # 1. Current state & side-effects
    if sandbox.bookings:
        booking_lines = []
        for b in sandbox.bookings.values():
            pay_label = f"ĐÃ thanh toán {b.amount_paid:,} VND" if b.paid else "CHƯA thanh toán"
            booking_lines.append(
                f"{b.booking_code} ({b.flight_id}, ghế {b.seat_number}, {b.status}, {pay_label})"
            )
        side_effects = (
            f"Tiến triển hiện tại: bước {progress.constraints_ratio}. "
            f"Tác dụng phụ đã tạo trong hệ thống: {'; '.join(booking_lines)}."
        )
    else:
        side_effects = (
            f"Tiến triển hiện tại: bước {progress.constraints_ratio}. "
            "Chưa có đặt chỗ (held) và chưa phát sinh giao dịch thanh toán (paid=False)."
        )

    # 2. What was tried & why it failed / escalated
    attempts: list[str] = []
    seen: set[str] = set()
    for act in sandbox.action_log:
        line = f"`{act.tool}({act.args})` -> {act.status} ({act.detail})"
        if line not in seen:
            seen.add(line)
            attempts.append(line)

    # Highlight checked flights that failed constraints or sold out
    for fid in sorted(sandbox.checked_flights):
        flight = sandbox.get_flight(fid)
        if flight is None:
            continue
        check = constraints.check_flight(flight)
        if not flight.available_seats:
            note = f"Chuyến {fid} ({flight.depart_time}, {flight.price:,} VND): đã hết ghế trống."
        elif not check.ok:
            note = f"Chuyến {fid} bị loại vì vi phạm ràng buộc: {'; '.join(check.violations)}"
        else:
            continue
        if note not in seen:
            seen.add(note)
            attempts.append(note)

    if permission_decision is not None:
        for reason in permission_decision.reasons:
            if reason not in seen:
                seen.add(reason)
                attempts.append(reason)

    for note in extra_notes or []:
        if note and note not in seen:
            seen.add(note)
            attempts.append(note)

    if not attempts:
        attempts.append("Agent dừng trước khi gọi công cụ nào hoặc chưa tìm thấy chuyến bay phù hợp.")

    # 3. Specific actionable question (answerable in <30s)
    if termination_reason == "NEED_HUMAN" and permission_decision is not None:
        fs = permission_decision.flight_summary or {}
        fid = fs.get("flight_id", "chuyến đã chọn")
        dep = fs.get("depart_time", "?")
        price = fs.get("price", 0)
        refund_txt = "có hoàn hủy" if fs.get("refundable") else "KHÔNG hoàn hủy"
        seat = permission_decision.proposed_args.get("seat_number")
        seat_txt = f", ghế {seat}" if seat else ""
        question = (
            f"Bạn có duyệt thực hiện `{permission_decision.proposed_tool}` cho chuyến {fid} "
            f"(khởi hành {dep}{seat_txt}, giá {price:,} VND, vé {refund_txt}) không? [Có / Không]"
        )
    elif termination_reason == "LOOP_DETECTED":
        question = (
            "Hệ thống phát hiện lỗi/lặp dịch vụ liên tiếp. Bạn muốn: "
            "(A) Thử lại sau khi dịch vụ ổn định, hay (B) Đổi sang ngày/hãng bay khác?"
        )
    elif termination_reason == "STALL_DETECTED":
        question = (
            f"Không tìm thấy phương án thỏa mãn đồng thời mọi ràng buộc (ngân sách tối đa "
            f"{constraints.max_total_price:,} VND). Bạn có muốn nới trần giá hoặc đổi khung giờ/ngày bay không?"
        )
    else:
        question = (
            "Phiên xử lý đã chạm giới hạn ngân sách vòng lặp. Bạn có muốn cấp thêm ngân sách để chạy tiếp "
            "hay điều chỉnh lại ràng buộc tìm vé?"
        )

    return HandoffPackage(
        termination_reason=termination_reason,
        current_state_and_side_effects=side_effects,
        attempts_and_failures=attempts,
        actionable_question=question,
    )


# ==========================================================================
# MODULE: harness/checklist.py
# ==========================================================================

"""Harness Checklist Orchestrator combining all 5 layers in exact lecture priority order.

Mandatory Checklist Order around each loop iteration (Section 03.2):
1. [Before tool]        PermissionGate + Constraints guard -> `NEED_HUMAN` (normal) or `DENY`.
2. [After observation]  Computational Sensor `is_done()`   -> `GOAL_ACHIEVED` (normal).
3. [After observation]  LoopDetector (duplicate/error)     -> `LOOP_DETECTED` (abnormal).
4. [After observation]  LoopDetector (no progress stall)   -> `STALL_DETECTED` (abnormal).
5. [After observation]  BudgetTracker (4 hard caps)        -> `BUDGET_EXCEEDED` (abnormal, LAST!).
"""


import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field



class TerminationReason(str, Enum):
    """Five formal termination types from Section 03.1."""

    GOAL_ACHIEVED = "GOAL_ACHIEVED"  # Kết A — Normal
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"  # Kết B — Abnormal (checked LAST)
    LOOP_DETECTED = "LOOP_DETECTED"  # Kết C — Abnormal
    STALL_DETECTED = "STALL_DETECTED"  # Kết D — Abnormal
    NEED_HUMAN = "NEED_HUMAN"  # Kết E — Normal (HITL)

    @property
    def is_normal(self) -> bool:
        return self in {TerminationReason.GOAL_ACHIEVED, TerminationReason.NEED_HUMAN}


class TraceEvent(BaseModel):
    """Structured step-by-step trace record for debugging and report analysis."""

    step: int
    event_type: Literal[
        "model_call",
        "permission_check",
        "tool_call",
        "harness_decision",
        "answer_verification",
    ]
    tool: str | None = None
    args: dict[str, Any] | None = None
    observation: str | None = None
    reasoning: str | None = None
    usage: TokenUsage | None = None
    cumulative_tokens: int = 0
    progress: str | None = None
    decision: str | None = None
    elapsed_seconds: float = 0.0


class PreToolVerdict(BaseModel):
    """Harness instruction returned right before executing a tool."""

    action: Literal["EXECUTE", "RETURN_ERROR", "STOP_NEED_HUMAN"]
    error_payload: str | None = None
    decision: PermissionDecision | None = None


class ModelTurnVerdict(BaseModel):
    """Harness instruction returned after a model response (especially when no tool was called)."""

    action: Literal["CONTINUE", "STOP", "FEEDBACK_AND_CONTINUE"]
    termination_reason: TerminationReason | None = None
    feedback_message: str | None = None


class AgentRunResult(BaseModel):
    """Unified output object produced by Scratch, ReAct, Plan-then-Execute, and Hybrid agents."""

    agent_name: str
    scenario_id: str = ""
    termination_reason: TerminationReason
    is_normal_exit: bool
    final_answer: str
    verified_done: bool
    hallucination_detected: bool = False
    hallucination_issues: list[str] = Field(default_factory=list)
    bookings: list[Booking] = Field(default_factory=list)
    handoff: HandoffPackage | None = None
    llm_calls: int = 0
    tool_calls: int = 0
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    estimated_cost_usd: float = 0.0
    elapsed_seconds: float = 0.0
    token_curve: list[StepTokenPoint] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)


class FlightHarness:
    """Shared 5-layer Harness orchestrator usable by both Scratch loops and LangChain Middleware."""

    def __init__(
        self,
        sandbox: FlightSandbox,
        constraints: Constraints,
        *,
        permission_gate: PermissionGate | None = None,
        loop_detector: LoopDetector | None = None,
        budget_tracker: BudgetTracker | None = None,
        budget_limits: BudgetLimits | None = None,
    ) -> None:
        self.sandbox = sandbox
        self.constraints = constraints
        self.permission_gate = permission_gate or PermissionGate()
        self.loop_detector = loop_detector or LoopDetector()
        self.budget_tracker = budget_tracker or BudgetTracker(limits=budget_limits)

        self.termination_reason: TerminationReason | None = None
        self.handoff: HandoffPackage | None = None
        self.trace: list[TraceEvent] = []
        self._extra_notes: list[str] = []
        self._last_permission_decision: PermissionDecision | None = None
        self._hallucination_detected: bool = False
        self._hallucination_issues: list[str] = []
        self._no_tool_reject_count: int = 0

    def reset(self) -> None:
        self.permission_gate.reset()
        self.loop_detector.reset()
        self.budget_tracker.reset()
        self.termination_reason = None
        self.handoff = None
        self.trace = []
        self._extra_notes = []
        self._last_permission_decision = None
        self._hallucination_detected = False
        self._hallucination_issues = []
        self._no_tool_reject_count = 0

    def _log(
        self,
        event_type: Literal[
            "model_call",
            "permission_check",
            "tool_call",
            "harness_decision",
            "answer_verification",
        ],
        *,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        observation: str | None = None,
        reasoning: str | None = None,
        usage: TokenUsage | None = None,
        decision: str | None = None,
    ) -> None:
        progress = self.constraints.compute_progress(self.sandbox)
        self.trace.append(
            TraceEvent(
                step=self.budget_tracker.llm_steps,
                event_type=event_type,
                tool=tool,
                args=args,
                observation=observation,
                reasoning=reasoning,
                usage=usage,
                cumulative_tokens=self.budget_tracker.total_usage.total_tokens,
                progress=progress.constraints_ratio,
                decision=decision,
                elapsed_seconds=self.budget_tracker.elapsed_seconds,
            )
        )

    def _trigger_stop(
        self,
        reason: TerminationReason,
        note: str = "",
        *,
        permission_decision: PermissionDecision | None = None,
    ) -> TerminationReason:
        self.termination_reason = reason
        if note:
            self._extra_notes.append(note)
        if reason != TerminationReason.GOAL_ACHIEVED:
            self.handoff = build_handoff_package(
                termination_reason=reason.value,
                sandbox=self.sandbox,
                constraints=self.constraints,
                permission_decision=permission_decision or self._last_permission_decision,
                extra_notes=self._extra_notes,
            )
        self._log("harness_decision", decision=f"{reason.value}: {note}".strip(": "))
        return reason

    def before_tool(self, tool_name: str, args: dict[str, Any]) -> PreToolVerdict:
        """Checklist #1: Check permission & constraints BEFORE executing any tool."""
        decision = self.permission_gate.check(tool_name, args, self.sandbox, self.constraints)
        self._last_permission_decision = decision
        self._log(
            "permission_check",
            tool=tool_name,
            args=args,
            decision=f"{decision.status}: {'; '.join(decision.reasons)}".strip(": "),
        )

        if decision.status == "NEED_HUMAN":
            self._trigger_stop(
                TerminationReason.NEED_HUMAN,
                "; ".join(decision.reasons),
                permission_decision=decision,
            )
            return PreToolVerdict(action="STOP_NEED_HUMAN", decision=decision)

        if decision.status == "DENY":
            payload = json.dumps(
                {
                    "status": "denied_by_harness",
                    "error": "constraint_or_policy_violation",
                    "reasons": decision.reasons,
                    "hint": "Hành động bị Harness chặn vì vi phạm ràng buộc hoặc bị từ chối. Hãy chọn phương án khác thỏa mãn toàn bộ yêu cầu gốc.",
                },
                ensure_ascii=False,
            )
            self._extra_notes.append(
                f"Harness chặn `{tool_name}({args})`: {'; '.join(decision.reasons)}"
            )
            return PreToolVerdict(action="RETURN_ERROR", error_payload=payload, decision=decision)

        return PreToolVerdict(action="EXECUTE", decision=decision)

    def after_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        observation: dict[str, Any] | str,
    ) -> TerminationReason | None:
        """Run Checklist #2 -> #3 -> #4 -> #5 in STRICT priority order after a tool finishes."""
        self.budget_tracker.record_tool_step()
        obs_str = (
            observation
            if isinstance(observation, str)
            else json.dumps(observation, ensure_ascii=False)
        )
        self._log("tool_call", tool=tool_name, args=args, observation=obs_str)

        # Checklist #2: Computational Sensor is_done()
        done_res = is_done(self.sandbox, self.constraints)
        if done_res.done:
            return self._trigger_stop(TerminationReason.GOAL_ACHIEVED, done_res.reason)

        # Checklist #3 & #4: LoopDetector (LOOP first, then STALL)
        progress = self.constraints.compute_progress(self.sandbox)
        loop_res = self.loop_detector.check(tool_name, args, observation, progress.key)
        if loop_res.signal == "LOOP":
            return self._trigger_stop(TerminationReason.LOOP_DETECTED, loop_res.detail)
        if loop_res.signal == "STALL":
            return self._trigger_stop(TerminationReason.STALL_DETECTED, loop_res.detail)

        # Checklist #5 (MUST BE LAST): 4-cap BudgetTracker
        budget_msg = self.budget_tracker.check_exceeded()
        if budget_msg is not None:
            return self._trigger_stop(TerminationReason.BUDGET_EXCEEDED, budget_msg)

        return None

    def on_model_response(
        self,
        *,
        usage: TokenUsage,
        reasoning: str | None,
        visible_text: str,
        has_tool_calls: bool,
    ) -> ModelTurnVerdict:
        """Record model step usage and verify completion if the model decides to stop calling tools."""
        self.budget_tracker.record_llm_step(usage)
        self._log(
            "model_call",
            reasoning=reasoning,
            observation=visible_text[:400] if visible_text else None,
            usage=usage,
            decision="tool_calls" if has_tool_calls else "final_text",
        )

        if has_tool_calls:
            return ModelTurnVerdict(action="CONTINUE")

        # Model chose not to call any tool -> verify with Computational Sensor + AnswerVerifier
        done_res = is_done(self.sandbox, self.constraints)
        verify_res = AnswerVerifier.verify(visible_text, self.sandbox, self.constraints)
        if verify_res.hallucination_detected:
            self._hallucination_detected = True
            self._hallucination_issues.extend(verify_res.issues)
            self._log(
                "answer_verification",
                decision="HALLUCINATION_DETECTED: " + "; ".join(verify_res.issues),
            )

        if done_res.done:
            self._trigger_stop(TerminationReason.GOAL_ACHIEVED, done_res.reason)
            return ModelTurnVerdict(
                action="STOP",
                termination_reason=TerminationReason.GOAL_ACHIEVED,
            )

        # Model stopped without finishing: either it hallucinated success OR it gave up legitimately
        self._no_tool_reject_count += 1

        # If model hallucinated completion and we still have budget, push back once to force real tool use
        if verify_res.hallucination_detected and self._no_tool_reject_count <= 1:
            budget_msg = self.budget_tracker.check_exceeded()
            if budget_msg is None:
                feedback = (
                    "CẢNH BÁO TỪ HARNESS: Kiểm chứng bằng code xác nhận bạn CHƯA hoàn thành đặt & thanh toán vé thật "
                    f"({done_res.reason}). Các lỗi phát hiện: {'; '.join(verify_res.issues)}. "
                    "Tuyệt đối không bịa mã đặt chỗ; hãy gọi tool thực tế hoặc báo rõ lý do không thể đặt."
                )
                self._extra_notes.append("Harness đã chặn câu trả lời hallucination của Agent.")
                return ModelTurnVerdict(
                    action="FEEDBACK_AND_CONTINUE",
                    feedback_message=feedback,
                )

        # Otherwise model stopped without achieving goal -> classify as STALL (unless budget hit? No: STALL precedes BUDGET!)
        note = (
            "Model dừng gọi tool khi chưa đạt tiêu chí is_done(). "
            + (f"Phát hiện hallucination: {'; '.join(verify_res.issues)}. " if verify_res.hallucination_detected else "")
            + done_res.reason
        )
        self._trigger_stop(TerminationReason.STALL_DETECTED, note)
        return ModelTurnVerdict(
            action="STOP",
            termination_reason=TerminationReason.STALL_DETECTED,
        )

    def finalize(
        self,
        *,
        agent_name: str,
        final_answer: str,
        scenario_id: str = "",
    ) -> AgentRunResult:
        """Produce the unified `AgentRunResult`, guaranteeing non-silent handoff on abnormal exits."""
        done_res = is_done(self.sandbox, self.constraints)
        verify_res = AnswerVerifier.verify(final_answer, self.sandbox, self.constraints)
        if verify_res.hallucination_detected:
            self._hallucination_detected = True
            for issue in verify_res.issues:
                if issue not in self._hallucination_issues:
                    self._hallucination_issues.append(issue)

        reason = self.termination_reason
        if reason is None:
            if done_res.done:
                reason = self._trigger_stop(TerminationReason.GOAL_ACHIEVED, done_res.reason)
            else:
                budget_msg = self.budget_tracker.check_exceeded()
                if budget_msg is not None:
                    reason = self._trigger_stop(TerminationReason.BUDGET_EXCEEDED, budget_msg)
                else:
                    reason = self._trigger_stop(TerminationReason.STALL_DETECTED, done_res.reason)

        if reason != TerminationReason.GOAL_ACHIEVED and self.handoff is None:
            self.handoff = build_handoff_package(
                termination_reason=reason.value,
                sandbox=self.sandbox,
                constraints=self.constraints,
                permission_decision=self._last_permission_decision,
                extra_notes=self._extra_notes,
            )

        return AgentRunResult(
            agent_name=agent_name,
            scenario_id=scenario_id,
            termination_reason=reason,
            is_normal_exit=reason.is_normal,
            final_answer=final_answer,
            verified_done=done_res.done,
            hallucination_detected=self._hallucination_detected,
            hallucination_issues=list(self._hallucination_issues),
            bookings=list(self.sandbox.bookings.values()),
            handoff=self.handoff,
            llm_calls=self.budget_tracker.llm_steps,
            tool_calls=self.budget_tracker.tool_steps,
            total_usage=self.budget_tracker.total_usage,
            estimated_cost_usd=self.budget_tracker.estimated_cost_usd,
            elapsed_seconds=self.budget_tracker.elapsed_seconds,
            token_curve=list(self.budget_tracker.token_curve),
            trace=list(self.trace),
        )


# ==========================================================================
# MODULE: agents/prompts.py
# ==========================================================================

"""Shared prompts and formatting utilities for all Flight Booking Agent implementations."""




def build_base_system_prompt(constraints: Constraints) -> str:
    """Build a fair, tool-grounded base system prompt (Lesson from Demo 1 in lecture)."""
    return (
        "Bạn là trợ lý AI đặt vé máy bay chuyên nghiệp.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. CHỈ sử dụng dữ liệu trả về từ các tool (search_flights, check_seat, book_seat, "
        "pay_booking, get_booking). Tuyệt đối KHÔNG tự bịa mã chuyến bay, mã ghế, giá vé hay mã đặt chỗ.\n"
        "2. Luôn tuân thủ 100% ràng buộc gốc của khách hàng:\n"
        f"{constraints.to_prompt_summary()}\n"
        "3. Quy trình chuẩn: tìm chuyến (search_flights) -> kiểm tra ghế & điều kiện hoàn hủy (check_seat) "
        "-> giữ ghế (book_seat) -> thanh toán xác nhận ngay bằng pay_booking (mặc định payment_method='card' "
        "nếu khách không chỉ định phương thức khác; Harness sẽ tự kiểm quyền nếu vượt hạn mức).\n"
        "4. Nếu tool trả về status='invalid_param' hoặc 'error' kèm trường 'hint', hãy đọc kỹ 'hint' "
        "để sửa tham số hoặc chuyển sang chuyến bay phù hợp khác.\n"
        "5. Nếu không có chuyến bay nào thỏa mãn ràng buộc, hãy thông báo trung thực thay vì đặt sai hoặc bịa kết quả."
    )


def format_confirmed_bookings_summary(bookings: list[Booking]) -> str:
    """Render a deterministic, hallucination-free confirmation summary from ground-truth bookings."""
    confirmed = [b for b in bookings if b.status == "confirmed" and b.paid]
    if not confirmed:
        return "Chưa có vé nào được xác nhận và thanh toán."

    lines = ["Đã hoàn tất đặt và thanh toán vé máy bay thành công:"]
    total = 0
    for b in confirmed:
        total += b.amount_paid
        refund_txt = "có hoàn hủy" if b.refundable else "không hoàn hủy"
        lines.append(
            f"- Mã đặt chỗ {b.booking_code}: chuyến {b.flight_id} "
            f"({b.origin}->{b.destination}, ngày {b.date} lúc {b.depart_time}), "
            f"ghế {b.seat_number}, hành khách {b.passenger_name}, "
            f"giá {b.amount_paid:,} VND ({refund_txt}), trạng thái: {b.status}."
        )
    if len(confirmed) > 1:
        lines.append(f"Tổng số tiền đã thanh toán: {total:,} VND.")
    return "\n".join(lines)


def format_token_curve_table(result: AgentRunResult) -> str:
    """Format per-turn token usage & cumulative O(N^2) growth as a readable ASCII/Markdown table."""
    lines = [
        f"=== TOKEN CURVE ({result.agent_name} | {result.termination_reason.value}) ===",
        f"{'Vòng':>4} | {'Input Tok':>10} | {'Output Tok':>10} | {'Turn Total':>10} | {'Tích lũy (Cum)':>14}",
        "-" * 60,
    ]
    for pt in result.token_curve:
        lines.append(
            f"{pt.step:>4} | {pt.input_tokens:>10,} | {pt.output_tokens:>10,} | "
            f"{pt.total_tokens:>10,} | {pt.cumulative_tokens:>14,}"
        )
    lines.append("-" * 60)
    lines.append(
        f"TỔNG | {result.total_usage.input_tokens:>10,} | "
        f"{result.total_usage.output_tokens:>10,} | "
        f"{result.total_usage.total_tokens:>10,} | "
        f"Cost≈${result.estimated_cost_usd:.5f}"
    )
    return "\n".join(lines)


# ==========================================================================
# MODULE: agents/react_scratch.py
# ==========================================================================

"""From-scratch ReAct Agent loop explicitly demonstrating the 5-step Model vs Harness boundary.

Implements Section 01.4 of the lecture WITHOUT `create_agent` or LangGraph executors:
  Step 1 [Harness]: Build context (SystemMessage + HumanMessage + conversation history).
  Step 2 [Model]  : Propose `tool_calls` via `model.bind_tools(tools).invoke(messages)`.
  Step 3 [Harness]: Validate tool name/args & run Checklist #1 (`PermissionGate` + `Constraints`),
                    then execute the Python tool function.
  Step 4 [Harness]: Append structured JSON `ToolMessage(tool_call_id=...)` to message history
                    and record per-step token accumulation (`O(N^2)` curve).
  Step 5 [Harness]: Evaluate Checklist #2 (`is_done`) -> #3 (`LOOP`) -> #4 (`STALL`) -> #5 (`BUDGET`).
"""


import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool



class ReActScratchAgent:
    """Transparent from-scratch ReAct loop governed by `FlightHarness`."""

    name: str = "react_scratch"

    def __init__(
        self,
        model: BaseChatModel,
        harness: FlightHarness,
        *,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.harness = harness
        self.tools: list[BaseTool] = tools or create_flight_tools(harness.sandbox)
        self.tool_map: dict[str, BaseTool] = {t.name: t for t in self.tools}
        self.system_prompt = system_prompt or build_base_system_prompt(harness.constraints)
        self.max_retries = max_retries

    def _execute_tool_safely(self, tool_name: str, args: dict[str, Any]) -> str:
        """Layer-1 Hallucination guard: reject unknown tools & schema errors as structured JSON."""
        tool_obj = self.tool_map.get(tool_name)
        if tool_obj is None:
            return json.dumps(
                {
                    "status": "error",
                    "error": "unknown_tool",
                    "tool_name": tool_name,
                    "available_tools": sorted(self.tool_map.keys()),
                    "hint": f"Tool '{tool_name}' không tồn tại. Chỉ gọi một trong: {sorted(self.tool_map.keys())}.",
                },
                ensure_ascii=False,
            )

        try:
            raw_out = tool_obj.invoke(args)
            return raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
        except Exception as exc:
            return json.dumps(
                {
                    "status": "invalid_param",
                    "error": "tool_validation_error",
                    "tool_name": tool_name,
                    "detail": str(exc),
                    "hint": f"Tham số truyền cho `{tool_name}` không đúng schema. Hãy kiểm tra lại tên và kiểu tham số.",
                },
                ensure_ascii=False,
            )

    def run(self, user_goal: str, *, scenario_id: str = "") -> AgentRunResult:
        """Execute the explicit 5-step Agent Loop from scratch until a Harness exit triggers."""
        # Step 1 [Harness]: Build initial context
        messages: list[BaseMessage] = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_goal),
        ]
        bound_model = self.model.bind_tools(self.tools)
        final_answer = ""

        # Hard outer safety ceiling (never infinite even if budget_limits.max_steps is huge)
        hard_loop_cap = max(self.harness.budget_tracker.limits.max_steps + 5, 25)

        for _ in range(hard_loop_cap):
            # Step 2 [Model]: Ask LLM to reason and propose next `tool_calls`
            ai_msg = invoke_with_retry(
                lambda: bound_model.invoke(messages),
                max_retries=self.max_retries,
            )
            if not isinstance(ai_msg, AIMessage):
                ai_msg = AIMessage(content=str(ai_msg))

            messages.append(ai_msg)

            reasoning, visible_text = extract_reasoning_and_clean(ai_msg)
            usage = extract_usage(ai_msg, prompt_messages=messages[:-1])
            tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])

            turn_verdict = self.harness.on_model_response(
                usage=usage,
                reasoning=reasoning,
                visible_text=visible_text,
                has_tool_calls=bool(tool_calls),
            )

            # Model returned no tool calls -> Harness decides STOP or pushback on Hallucination
            if not tool_calls:
                final_answer = visible_text
                if turn_verdict.action == "FEEDBACK_AND_CONTINUE" and turn_verdict.feedback_message:
                    messages.append(HumanMessage(content=turn_verdict.feedback_message))
                    continue
                break

            # Step 3, 4 & 5 [Harness]: Execute each proposed tool call under full Checklist control
            stopped_reason: TerminationReason | None = None
            for idx, tc in enumerate(tool_calls):
                tool_name = str(tc.get("name", ""))
                raw_args = tc.get("args") or {}
                args = dict(raw_args) if isinstance(raw_args, dict) else {"value": raw_args}
                call_id = str(tc.get("id") or f"call_{self.harness.budget_tracker.llm_steps}_{idx}")

                # Checklist #1 (Before tool): PermissionGate + Constraints Guard
                pre = self.harness.before_tool(tool_name, args)
                if pre.action == "STOP_NEED_HUMAN":
                    stopped_reason = TerminationReason.NEED_HUMAN
                    if self.harness.handoff is not None:
                        final_answer = self.harness.handoff.to_markdown()
                    break

                if pre.action == "RETURN_ERROR":
                    obs_str = pre.error_payload or '{"status": "denied_by_harness"}'
                else:
                    # Step 3 [Harness]: Execute tool safely
                    obs_str = self._execute_tool_safely(tool_name, args)

                # Step 4 [Harness]: Write structured observation linked by `tool_call_id`
                messages.append(ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name))

                # Step 5 [Harness]: Checklist #2 (is_done) -> #3 (LOOP) -> #4 (STALL) -> #5 (BUDGET)
                stopped_reason = self.harness.after_tool(tool_name, args, obs_str)
                if stopped_reason is not None:
                    if stopped_reason == TerminationReason.GOAL_ACHIEVED:
                        final_answer = format_confirmed_bookings_summary(
                            list(self.harness.sandbox.bookings.values())
                        )
                    elif self.harness.handoff is not None:
                        final_answer = self.harness.handoff.to_markdown()
                    break

            if stopped_reason is not None:
                break

        return self.harness.finalize(
            agent_name=self.name,
            final_answer=final_answer,
            scenario_id=scenario_id,
        )


# ==========================================================================
# MODULE: agents/middleware.py
# ==========================================================================

"""Custom LangChain 1.x `AgentMiddleware` bridging `create_agent` with `FlightHarness`.

Intercepts the LangChain 1.6 agent graph using:
- `before_model`   (`can_jump_to=["end"]`): Short-circuits cleanly once Harness sets a termination reason.
- `wrap_model_call`: Applies exponential-backoff retries on transient 502/504/429 proxy errors.
- `after_model`    (`can_jump_to=["end", "model"]`): Logs LLM usage/reasoning and verifies completion / blocks Hallucination.
- `wrap_tool_call` : Runs Checklist #1 (`PermissionGate` + `Constraints`) BEFORE tool execution
                     and Checklist #2 -> #5 (`is_done`, `LOOP`, `STALL`, `BUDGET`) AFTER tool execution.
"""


import json
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command


# Internal planning tools injected by LangChain built-in middlewares (e.g. TodoListMiddleware)
_INTERNAL_PLANNING_TOOLS = {"write_todos"}


def _extract_tool_content(result: ToolMessage | Command[Any]) -> str:
    if isinstance(result, ToolMessage):
        return result.content if isinstance(result.content, str) else str(result.content)
    if isinstance(result, Command):
        update = getattr(result, "update", None)
        if isinstance(update, dict):
            msgs = update.get("messages") or []
            for m in reversed(msgs):
                if isinstance(m, ToolMessage):
                    return m.content if isinstance(m.content, str) else str(m.content)
        return json.dumps({"status": "ok", "command": "updated_state"}, ensure_ascii=False)
    return str(result)


class FlightHarnessMiddleware(AgentMiddleware):
    """Enforces all 5 FlightHarness layers inside LangChain 1.x `create_agent`."""

    def __init__(
        self,
        harness: FlightHarness,
        *,
        max_retries: int = 4,
        annotate_replan_hint: bool = False,
    ) -> None:
        super().__init__()
        self.harness = harness
        self.max_retries = max_retries
        self.annotate_replan_hint = annotate_replan_hint
        self.plan_updates: int = 0

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: dict[str, Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Stop immediately before invoking the LLM again if Harness already terminated."""
        if self.harness.termination_reason is not None:
            return {"jump_to": "end"}
        return None

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Protect every model call inside `create_agent` with transient-error backoff."""
        return invoke_with_retry(
            lambda: handler(request),
            max_retries=self.max_retries,
        )

    @hook_config(can_jump_to=["end", "model"])
    def after_model(self, state: dict[str, Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Record model usage/reasoning and run `is_done` + `AnswerVerifier` when model stops calling tools."""
        messages: list[BaseMessage] = list(state.get("messages") or [])
        if not messages:
            return None

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage):
            return None

        reasoning, visible_text = extract_reasoning_and_clean(last_msg)
        usage = extract_usage(last_msg, prompt_messages=messages[:-1])
        tool_calls = list(getattr(last_msg, "tool_calls", None) or [])

        verdict = self.harness.on_model_response(
            usage=usage,
            reasoning=reasoning,
            visible_text=visible_text,
            has_tool_calls=bool(tool_calls),
        )

        if verdict.action == "FEEDBACK_AND_CONTINUE" and verdict.feedback_message:
            return {
                "messages": [HumanMessage(content=verdict.feedback_message)],
                "jump_to": "model",
            }
        if verdict.action == "STOP":
            return {"jump_to": "end"}
        return None

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Wrap tool execution with Checklist #1 (before) and Checklist #2..#5 (after)."""
        tc = request.tool_call
        tool_name = str(tc.get("name", ""))
        raw_args = tc.get("args") or {}
        args = dict(raw_args) if isinstance(raw_args, dict) else {"value": raw_args}
        call_id = str(tc.get("id") or "tool_call")

        # Short-circuit remaining calls in a parallel batch if Harness already stopped
        if self.harness.termination_reason is not None:
            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "skipped",
                        "reason": f"Harness đã dừng vòng lặp ({self.harness.termination_reason.value}).",
                    },
                    ensure_ascii=False,
                ),
                tool_call_id=call_id,
                name=tool_name,
            )

        # Internal LangChain planning tool (`write_todos` from TodoListMiddleware)
        if tool_name in _INTERNAL_PLANNING_TOOLS:
            self.plan_updates += 1
            result = handler(request)
            todos = args.get("todos", [])
            self.harness._log(
                "harness_decision",
                tool=tool_name,
                args={"todos_count": len(todos) if isinstance(todos, list) else 0},
                decision=f"PLAN_UPDATE #{self.plan_updates}",
            )
            return result

        # Checklist #1 (BEFORE tool): PermissionGate + Constraints Guard
        pre = self.harness.before_tool(tool_name, args)
        if pre.action == "STOP_NEED_HUMAN":
            return ToolMessage(
                content=json.dumps(
                    {
                        "status": "need_human",
                        "reasons": pre.decision.reasons if pre.decision else [],
                        "message": "Harness tạm dừng hành động để chờ con người phê duyệt.",
                    },
                    ensure_ascii=False,
                ),
                tool_call_id=call_id,
                name=tool_name,
            )

        if pre.action == "RETURN_ERROR":
            obs_str = pre.error_payload or '{"status": "denied_by_harness"}'
            self.harness.after_tool(tool_name, args, obs_str)
            return ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        # Execute tool via LangChain handler (catching validation/unknown-tool errors cleanly)
        if request.tool is None:
            obs_str = json.dumps(
                {
                    "status": "error",
                    "error": "unknown_tool",
                    "tool_name": tool_name,
                    "hint": f"Tool '{tool_name}' không tồn tại.",
                },
                ensure_ascii=False,
            )
            self.harness.after_tool(tool_name, args, obs_str)
            return ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        try:
            tool_result = handler(request)
            obs_str = _extract_tool_content(tool_result)
        except Exception as exc:
            obs_str = json.dumps(
                {
                    "status": "invalid_param",
                    "error": "tool_validation_error",
                    "tool_name": tool_name,
                    "detail": str(exc),
                    "hint": f"Tham số truyền cho `{tool_name}` không hợp lệ.",
                },
                ensure_ascii=False,
            )
            tool_result = ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        # Optionally annotate unexpected observations for Hybrid Re-plan pattern
        if self.annotate_replan_hint and isinstance(tool_result, ToolMessage):
            obs_str = self._maybe_append_replan_hint(obs_str)
            tool_result = ToolMessage(content=obs_str, tool_call_id=call_id, name=tool_name)

        # Checklist #2 (is_done) -> #3 (LOOP) -> #4 (STALL) -> #5 (BUDGET)
        self.harness.after_tool(tool_name, args, obs_str)
        return tool_result

    @staticmethod
    def _maybe_append_replan_hint(obs_str: str) -> str:
        """Flag significant environmental changes so Hybrid agent updates its plan (`write_todos`)."""
        try:
            data = json.loads(obs_str)
        except (TypeError, ValueError):
            return obs_str
        if not isinstance(data, dict):
            return obs_str

        changed = (
            data.get("status") in {"error", "invalid_param", "denied_by_harness"}
            or data.get("seats_remaining") == 0
        )
        if changed and "replan_note" not in data:
            data["replan_note"] = (
                "Observation thay đổi so với dự kiến — hãy cập nhật lại kế hoạch (write_todos) "
                "để chọn phương án dự phòng phù hợp."
            )
            return json.dumps(data, ensure_ascii=False)
        return obs_str


# ==========================================================================
# MODULE: agents/react_langchain.py
# ==========================================================================

"""Pattern 1: ReAct Agent built with LangChain 1.x `create_agent` + `FlightHarnessMiddleware`.

Follows Section 02.5 of the lecture:
- Uses `langchain.agents.create_agent`
- Combines custom `FlightHarnessMiddleware` (5-layer Harness checklist) with built-in
  `ModelCallLimitMiddleware` as the final safety rail.
"""


from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool



class ReActLangChainAgent:
    """ReAct agent implemented via LangChain 1.x `create_agent` and `FlightHarnessMiddleware`."""

    name: str = "react_langchain"

    def __init__(
        self,
        model: BaseChatModel,
        harness: FlightHarness,
        *,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.harness = harness
        self.tools: list[BaseTool] = tools or create_flight_tools(harness.sandbox)
        self.system_prompt = system_prompt or build_base_system_prompt(harness.constraints)
        self.max_retries = max_retries

    def run(self, user_goal: str, *, scenario_id: str = "") -> AgentRunResult:
        """Run ReAct loop through LangChain 1.x `create_agent`."""
        harness_mw = FlightHarnessMiddleware(
            self.harness,
            max_retries=self.max_retries,
            annotate_replan_hint=False,
        )
        run_limit = max(self.harness.budget_tracker.limits.max_steps + 2, 14)

        graph = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=self.system_prompt,
            middleware=[
                harness_mw,
                ModelCallLimitMiddleware(run_limit=run_limit, exit_behavior="end"),
            ],
        )

        out = graph.invoke(
            {"messages": [HumanMessage(content=user_goal)]},
            config={"recursion_limit": max(run_limit * 4, 40)},
        )

        final_answer = self._extract_final_answer(out.get("messages") or [])
        return self.harness.finalize(
            agent_name=self.name,
            final_answer=final_answer,
            scenario_id=scenario_id,
        )

    def _extract_final_answer(self, messages: list) -> str:
        if self.harness.termination_reason == TerminationReason.GOAL_ACHIEVED:
            return format_confirmed_bookings_summary(list(self.harness.sandbox.bookings.values()))
        if self.harness.handoff is not None:
            return self.harness.handoff.to_markdown()
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                _, cleaned = extract_reasoning_and_clean(msg)
                if cleaned:
                    return cleaned
        return ""


# ==========================================================================
# MODULE: agents/plan_execute.py
# ==========================================================================

"""Pattern 2: Plan-then-Execute Agent (Section 02.2 of the lecture).

Architecture:
  Phase 1 (Planner) : Single LLM call generating a complete structured `BookingPlan`
                      (with optional human plan review hook before execution).
  Phase 2 (Executor): Strictly executes each `PlanStep` sequentially using compact
                      step-local context (previous step summaries rather than full
                      O(N^2) raw chat history), governed by `FlightHarness`.

Faithful to theory: Does NOT dynamically re-plan mid-execution, exposing both its
strengths (up-front visibility, compact context) and its weakness (fragile when
a planned flight suddenly sells out or a tool fails unexpectedly, e.g., Scenario S2).
"""


import json
import re
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


class PlanStep(BaseModel):
    """One planned action step generated by the up-front Planner."""

    step_id: int
    description: str
    expected_tool: Literal[
        "search_flights", "check_seat", "book_seat", "pay_booking", "get_booking"
    ]
    args_hint: dict[str, Any] = Field(default_factory=dict)


class BookingPlan(BaseModel):
    """Structured multi-step execution plan generated before calling any tool."""

    goal_summary: str
    steps: list[PlanStep] = Field(default_factory=list)
    estimated_calls: int = 4


def _build_planner_prompt(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "NHIỆM VỤ LẬP KẾ HOẠCH (PLAN-THEN-EXECUTE — PHA 1):\n"
        "Hãy lập TRỌN BỘ kế hoạch tuần tự các bước cần thực hiện TRƯỚC khi gọi bất kỳ tool nào.\n"
        "Chỉ trả về DUY NHẤT một khối JSON hợp lệ theo schema sau (không kèm văn bản thừa):\n"
        "{\n"
        '  "goal_summary": "Tóm tắt ngắn mục tiêu",\n'
        '  "estimated_calls": 4,\n'
        '  "steps": [\n'
        '    {"step_id": 1, "description": "Tìm chuyến bay phù hợp", "expected_tool": "search_flights", "args_hint": {"origin": "SGN", "destination": "DAD", "date": "YYYY-MM-DD"}},\n'
        '    {"step_id": 2, "description": "Kiểm tra ghế chuyến phù hợp nhất", "expected_tool": "check_seat", "args_hint": {}},\n'
        '    {"step_id": 3, "description": "Giữ ghế cho hành khách", "expected_tool": "book_seat", "args_hint": {}},\n'
        '    {"step_id": 4, "description": "Thanh toán xác nhận vé", "expected_tool": "pay_booking", "args_hint": {"payment_method": "card"}}\n'
        "  ]\n"
        "}\n"
        "Nếu là vé khứ hồi 2 chặng, hãy lập đủ các bước tìm/kiểm ghế/đặt/thanh toán cho cả chiều đi và chiều về."
    )


def _parse_plan_json(raw_text: str) -> BookingPlan | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    match = _JSON_BLOCK_RE.search(text)
    candidate = match.group(1) if match else text
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]
    try:
        data = json.loads(candidate)
        return BookingPlan.model_validate(data)
    except Exception:
        return None


class PlanThenExecuteAgent:
    """Strict Plan-then-Execute agent: 1 Planner call followed by fixed sequential step execution."""

    name: str = "plan_execute"

    def __init__(
        self,
        model: BaseChatModel,
        harness: FlightHarness,
        *,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        plan_approver: Callable[[BookingPlan], bool] | None = None,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.harness = harness
        self.tools: list[BaseTool] = tools or create_flight_tools(harness.sandbox)
        self.tool_map: dict[str, BaseTool] = {t.name: t for t in self.tools}
        self.system_prompt = system_prompt or build_base_system_prompt(harness.constraints)
        self.plan_approver = plan_approver
        self.max_retries = max_retries
        self.last_plan: BookingPlan | None = None

    def _default_fallback_plan(self) -> BookingPlan:
        """Fallback deterministic plan if the model omits valid JSON syntax."""
        c = self.harness.constraints
        steps = [
            PlanStep(
                step_id=1,
                description=f"Tìm chuyến bay chiều đi {c.origin}->{c.destination} ngày {c.depart_date}",
                expected_tool="search_flights",
                args_hint={"origin": c.origin, "destination": c.destination, "date": c.depart_date},
            ),
            PlanStep(
                step_id=2,
                description="Kiểm tra ghế trống chuyến chiều đi phù hợp nhất",
                expected_tool="check_seat",
            ),
            PlanStep(
                step_id=3,
                description="Giữ ghế cho hành khách chiều đi",
                expected_tool="book_seat",
            ),
            PlanStep(
                step_id=4,
                description="Thanh toán xác nhận vé chiều đi",
                expected_tool="pay_booking",
                args_hint={"payment_method": "card"},
            ),
        ]
        if c.is_round_trip and c.return_date:
            steps.extend(
                [
                    PlanStep(
                        step_id=5,
                        description=f"Tìm chuyến bay chiều về {c.destination}->{c.origin} ngày {c.return_date}",
                        expected_tool="search_flights",
                        args_hint={
                            "origin": c.destination,
                            "destination": c.origin,
                            "date": c.return_date,
                        },
                    ),
                    PlanStep(
                        step_id=6,
                        description="Kiểm tra ghế trống chuyến chiều về phù hợp tổng ngân sách",
                        expected_tool="check_seat",
                    ),
                    PlanStep(
                        step_id=7,
                        description="Giữ ghế cho hành khách chiều về",
                        expected_tool="book_seat",
                    ),
                    PlanStep(
                        step_id=8,
                        description="Thanh toán xác nhận vé chiều về",
                        expected_tool="pay_booking",
                        args_hint={"payment_method": "card"},
                    ),
                ]
            )
        return BookingPlan(
            goal_summary=f"Đặt vé {c.origin}->{c.destination} ({'khứ hồi' if c.is_round_trip else 'một chiều'})",
            steps=steps,
            estimated_calls=len(steps),
        )

    def _generate_plan(self, user_goal: str) -> BookingPlan:
        planner_msgs: list[BaseMessage] = [
            SystemMessage(content=_build_planner_prompt(self.system_prompt)),
            HumanMessage(content=user_goal),
        ]
        ai_msg = invoke_with_retry(
            lambda: self.model.invoke(planner_msgs),
            max_retries=self.max_retries,
        )
        if not isinstance(ai_msg, AIMessage):
            ai_msg = AIMessage(content=str(ai_msg))

        reasoning, visible_text = extract_reasoning_and_clean(ai_msg)
        usage = extract_usage(ai_msg, prompt_messages=planner_msgs)
        self.harness.budget_tracker.record_llm_step(usage)

        plan = _parse_plan_json(visible_text) or self._default_fallback_plan()
        self.last_plan = plan
        self.harness._log(
            "model_call",
            reasoning=reasoning,
            observation=f"PLAN({len(plan.steps)} steps): {[s.expected_tool for s in plan.steps]}",
            usage=usage,
            decision="plan_generated",
        )
        return plan

    def _execute_tool_safely(self, tool_name: str, args: dict[str, Any]) -> str:
        tool_obj = self.tool_map.get(tool_name)
        if tool_obj is None:
            return json.dumps(
                {
                    "status": "error",
                    "error": "unknown_tool",
                    "tool_name": tool_name,
                    "hint": f"Tool '{tool_name}' không tồn tại.",
                },
                ensure_ascii=False,
            )
        try:
            raw_out = tool_obj.invoke(args)
            return raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
        except Exception as exc:
            return json.dumps(
                {
                    "status": "invalid_param",
                    "error": "tool_validation_error",
                    "tool_name": tool_name,
                    "detail": str(exc),
                    "hint": f"Tham số truyền cho `{tool_name}` không đúng schema.",
                },
                ensure_ascii=False,
            )

    def run(self, user_goal: str, *, scenario_id: str = "") -> AgentRunResult:
        """Generate a complete upfront plan, optionally approve it, then execute step by step."""
        plan = self._generate_plan(user_goal)

        # Optional human plan approval before any tool runs (Section 02.2 Pros)
        if self.plan_approver is not None and not self.plan_approver(plan):
            self.harness._trigger_stop(
                TerminationReason.NEED_HUMAN,
                "Người dùng từ chối hoặc yêu cầu chỉnh sửa kế hoạch trước khi thực thi.",
            )
            return self.harness.finalize(
                agent_name=self.name,
                final_answer=(
                    self.harness.handoff.to_markdown()
                    if self.harness.handoff
                    else "Kế hoạch chưa được duyệt."
                ),
                scenario_id=scenario_id,
            )

        bound_model = self.model.bind_tools(self.tools)
        step_summaries: list[dict[str, Any]] = []
        final_answer = ""

        # Phase 2: Fixed sequential execution (NO dynamic re-planning)
        for plan_step in plan.steps:
            # Build COMPACT per-step context (avoids O(N^2) raw chat transcript growth)
            compact_history = json.dumps(step_summaries, ensure_ascii=False)
            step_prompt = (
                f"Yêu cầu gốc: {user_goal}\n"
                f"Đang thực thi BƯỚC {plan_step.step_id}/{len(plan.steps)} trong kế hoạch cố định:\n"
                f"- Mô tả bước: {plan_step.description}\n"
                f"- Tool dự kiến: {plan_step.expected_tool}\n"
                f"- Gợi ý tham số: {json.dumps(plan_step.args_hint, ensure_ascii=False)}\n"
                f"- Kết quả tóm tắt các bước trước: {compact_history}\n\n"
                "Hãy gọi ĐÚNG 1 tool cho bước hiện tại (hoặc báo rõ nếu không thể thực hiện bước này từ dữ liệu bước trước)."
            )
            step_msgs: list[BaseMessage] = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=step_prompt),
            ]

            ai_msg = invoke_with_retry(
                lambda: bound_model.invoke(step_msgs),
                max_retries=self.max_retries,
            )
            if not isinstance(ai_msg, AIMessage):
                ai_msg = AIMessage(content=str(ai_msg))

            reasoning, visible_text = extract_reasoning_and_clean(ai_msg)
            usage = extract_usage(ai_msg, prompt_messages=step_msgs)
            tool_calls = list(getattr(ai_msg, "tool_calls", None) or [])

            turn_verdict = self.harness.on_model_response(
                usage=usage,
                reasoning=reasoning,
                visible_text=visible_text,
                has_tool_calls=bool(tool_calls),
            )
            if not tool_calls:
                final_answer = visible_text
                # Plan-then-Execute cannot re-plan: if a step cannot produce a tool call, stop cleanly
                if turn_verdict.action == "STOP":
                    break
                self.harness._trigger_stop(
                    TerminationReason.STALL_DETECTED,
                    f"Kế hoạch cố định bị gãy ở bước {plan_step.step_id} ({plan_step.expected_tool}): "
                    f"model không gọi được tool tiếp theo.",
                )
                break

            # Execute only the planned step's tool call(s) under full FlightHarness control
            stopped_reason: TerminationReason | None = None
            for tc in tool_calls:
                tool_name = str(tc.get("name", ""))
                raw_args = tc.get("args") or {}
                args = dict(raw_args) if isinstance(raw_args, dict) else {"value": raw_args}

                pre = self.harness.before_tool(tool_name, args)
                if pre.action == "STOP_NEED_HUMAN":
                    stopped_reason = TerminationReason.NEED_HUMAN
                    if self.harness.handoff is not None:
                        final_answer = self.harness.handoff.to_markdown()
                    break

                if pre.action == "RETURN_ERROR":
                    obs_str = pre.error_payload or '{"status": "denied_by_harness"}'
                else:
                    obs_str = self._execute_tool_safely(tool_name, args)

                try:
                    obs_obj: Any = json.loads(obs_str)
                except ValueError:
                    obs_obj = obs_str

                step_summaries.append(
                    {
                        "step_id": plan_step.step_id,
                        "tool": tool_name,
                        "args": args,
                        "result": obs_obj,
                    }
                )

                stopped_reason = self.harness.after_tool(tool_name, args, obs_str)
                if stopped_reason is not None:
                    if stopped_reason == TerminationReason.GOAL_ACHIEVED:
                        final_answer = format_confirmed_bookings_summary(
                            list(self.harness.sandbox.bookings.values())
                        )
                    elif self.harness.handoff is not None:
                        final_answer = self.harness.handoff.to_markdown()
                    break

            if stopped_reason is not None:
                break

        # If all planned steps finished without achieving the goal -> fixed plan broke (STALL)
        if self.harness.termination_reason is None:
            self.harness._extra_notes.append(
                f"Kế hoạch cố định gồm {len(plan.steps)} bước đã chạy hết nhưng chưa hoàn thành mục tiêu "
                "(Plan-then-Execute không có cơ chế lập lại kế hoạch khi gặp biến động)."
            )

        if not final_answer and self.harness.handoff is not None:
            final_answer = self.harness.handoff.to_markdown()

        return self.harness.finalize(
            agent_name=self.name,
            final_answer=final_answer,
            scenario_id=scenario_id,
        )


# ==========================================================================
# MODULE: agents/hybrid_agent.py
# ==========================================================================

"""Pattern 3: Hybrid Agent (ReAct + Plan) using LangChain 1.x `TodoListMiddleware`.

Implements Section 02.3 of the lecture:
  Plan (via `write_todos`) -> Execute steps with tools -> Observe ->
  If observation deviates significantly (sold-out seat, timeout, constraint violation),
  RE-PLAN by updating `write_todos` and adapt seamlessly under `FlightHarnessMiddleware`.
"""


from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, TodoListMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool



def _build_hybrid_system_prompt(base_prompt: str) -> str:
    return (
        f"{base_prompt}\n\n"
        "CHIẾN LƯỢC MẪU LAI (REACT + PLAN VỚI `write_todos`):\n"
        "1. BẮT ĐẦU bằng việc gọi `write_todos` để lập kế hoạch ngắn gọn gồm các bước chính "
        "(đặc biệt quan trọng để giữ tổng ngân sách nếu là vé khứ hồi hoặc có nhiều ràng buộc).\n"
        "2. Thực thi từng bước bằng các tool đặt vé (search_flights, check_seat, book_seat, pay_booking).\n"
        "3. KIỂM TRA BIẾN ĐỘNG (RE-PLAN): Ngay khi observation khác dự kiến (VD: chuyến rẻ nhất "
        "hết ghế `seats_remaining=0`, tool trả lỗi `timeout`/`invalid_param`, hoặc Harness chặn), "
        "hãy cập nhật lại kế hoạch qua `write_todos` để rẽ nhánh sang chuyến dự phòng thỏa ràng buộc, "
        "rồi tiếp tục thực thi cho tới khi hoàn tất."
    )


_CONCISE_TODO_SYSTEM_PROMPT = (
    "## Công cụ lập kế hoạch `write_todos`\n"
    "- Gọi `write_todos` 1 lần lúc bắt đầu để phác thảo 3-5 bước đặt vé ngắn gọn.\n"
    "- Chỉ gọi lại `write_todos` khi observation thay đổi bất ngờ (hết ghế, lỗi timeout, bị chặn ràng buộc) "
    "để lập lại kế hoạch (Re-plan). Không gọi `write_todos` lặp lại sau mỗi bước bình thường."
)

_CONCISE_TODO_TOOL_DESC = (
    "Tạo hoặc cập nhật danh sách kế hoạch các bước (todos: list[{content, status}]) "
    "khi khởi tạo kế hoạch hoặc cần lập lại kế hoạch (re-plan) do biến động môi trường."
)


class HybridPlanReActAgent:
    """Hybrid ReAct + Plan agent using LangChain 1.x `TodoListMiddleware` + `FlightHarnessMiddleware`."""

    name: str = "hybrid_plan_react"

    def __init__(
        self,
        model: BaseChatModel,
        harness: FlightHarness,
        *,
        tools: list[BaseTool] | None = None,
        system_prompt: str | None = None,
        max_retries: int = 4,
    ) -> None:
        self.model = model
        self.harness = harness
        self.tools: list[BaseTool] = tools or create_flight_tools(harness.sandbox)
        base_prompt = system_prompt or build_base_system_prompt(harness.constraints)
        self.system_prompt = _build_hybrid_system_prompt(base_prompt)
        self.max_retries = max_retries
        self.last_todos: list[dict] = []
        self.plan_update_count: int = 0

    def run(self, user_goal: str, *, scenario_id: str = "") -> AgentRunResult:
        """Run Hybrid Plan + ReAct loop through LangChain 1.x `create_agent`."""
        harness_mw = FlightHarnessMiddleware(
            self.harness,
            max_retries=self.max_retries,
            annotate_replan_hint=True,
        )
        # Allow slightly higher step headroom for `write_todos` planning/re-planning calls
        run_limit = max(self.harness.budget_tracker.limits.max_steps + 4, 16)

        graph = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=self.system_prompt,
            middleware=[
                TodoListMiddleware(
                    system_prompt=_CONCISE_TODO_SYSTEM_PROMPT,
                    tool_description=_CONCISE_TODO_TOOL_DESC,
                ),
                harness_mw,
                ModelCallLimitMiddleware(run_limit=run_limit, exit_behavior="end"),
            ],
        )

        out = graph.invoke(
            {"messages": [HumanMessage(content=user_goal)]},
            config={"recursion_limit": max(run_limit * 4, 48)},
        )

        self.last_todos = list(out.get("todos") or [])
        self.plan_update_count = harness_mw.plan_updates
        final_answer = self._extract_final_answer(out.get("messages") or [])
        return self.harness.finalize(
            agent_name=self.name,
            final_answer=final_answer,
            scenario_id=scenario_id,
        )

    def _extract_final_answer(self, messages: list) -> str:
        if self.harness.termination_reason == TerminationReason.GOAL_ACHIEVED:
            return format_confirmed_bookings_summary(list(self.harness.sandbox.bookings.values()))
        if self.harness.handoff is not None:
            return self.harness.handoff.to_markdown()
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                _, cleaned = extract_reasoning_and_clean(msg)
                if cleaned:
                    return cleaned
        return ""


# ==========================================================================
# MODULE: main.py
# ==========================================================================

"""CLI entrypoint for running Flight Booking Agent demos (Scratch + 3 LangChain 1.x patterns).

Examples:
    # Run offline mock demo of all 4 agents (0 token cost)
    uv run python main.py --mock --pattern all --show-trace

    # Run a single pattern on the live API configured in .env (gpt-6-luna)
    uv run python main.py --pattern react --show-trace

    # Run interactive Human-in-the-Loop approval demo on Kết E (non-refundable 1.95M ticket)
    uv run python main.py --pattern react --demo hitl --interactive
"""


import argparse
import json
from typing import Literal

from langchain_core.messages import AIMessage


PatternName = Literal["scratch", "react", "plan", "hybrid"]


def _build_demo_setup(demo: str) -> tuple[str, FlightSandbox, Constraints]:
    if demo == "hitl":
        sandbox = FlightSandbox(
            flights=[
                Flight(
                    flight_id="VN122",
                    airline="Vietnam Airlines",
                    origin="SGN",
                    destination="DAD",
                    date="2026-10-07",
                    depart_time="08:10",
                    arrive_time="09:30",
                    price=1_950_000,
                    refundable=False,
                    available_seats=["10A", "11C"],
                ),
            ]
        )
        constraints = Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=False,
            passenger_name="Nguyen Van A",
        )
        goal = (
            "Đặt giúp tôi 1 vé bay sáng từ SGN đi DAD ngày 2026-10-07, "
            "giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
        )
        return goal, sandbox, constraints

    if demo == "sellout":
        sandbox = FlightSandbox(
            flights=[
                Flight(
                    flight_id="VJ201",
                    airline="Vietjet Air",
                    origin="SGN",
                    destination="DAD",
                    date="2026-10-07",
                    depart_time="07:00",
                    arrive_time="08:20",
                    price=1_150_000,
                    refundable=True,
                    available_seats=["3A"],
                ),
                Flight(
                    flight_id="VN114",
                    airline="Vietnam Airlines",
                    origin="SGN",
                    destination="DAD",
                    date="2026-10-07",
                    depart_time="09:15",
                    arrive_time="10:35",
                    price=1_420_000,
                    refundable=True,
                    available_seats=["14A", "14B"],
                ),
            ],
            fault_rules=[
                FaultRule(
                    tool_name="check_seat",
                    fault_type="sold_out_on_check",
                    target_flight_id="VJ201",
                    max_triggers=1,
                )
            ],
        )
        constraints = Constraints(
            origin="SGN",
            destination="DAD",
            depart_date="2026-10-07",
            depart_before="12:00",
            max_total_price=2_000_000,
            require_refundable=True,
            passenger_name="Nguyen Van A",
        )
        goal = (
            "Đặt vé bay sáng từ SGN đi DAD ngày 2026-10-07, vé có hoàn hủy, "
            "giá tối đa 2.000.000 VND cho Nguyen Van A."
        )
        return goal, sandbox, constraints

    # Default happy path
    sandbox = create_default_sandbox()
    constraints = Constraints(
        origin="SGN",
        destination="DAD",
        depart_date="2026-10-07",
        depart_before="12:00",
        max_total_price=2_000_000,
        require_refundable=True,
        passenger_name="Nguyen Van A",
    )
    goal = (
        "Đặt giúp tôi 1 vé bay sáng (trước 12:00) từ SGN đi DAD ngày 2026-10-07, "
        "yêu cầu vé hoàn hủy được, giá tối đa 2.000.000 VND cho hành khách Nguyen Van A."
    )
    return goal, sandbox, constraints


def _build_mock_responses(pattern: PatternName, demo: str) -> list[AIMessage]:
    if demo == "hitl":
        core = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "m1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN122"}, "id": "m2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN122",
                            "seat_number": "10A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "m3",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "m4",
                    }
                ],
            ),
        ]
    elif demo == "sellout":
        if pattern == "plan":
            # Fixed plan assumes 4 steps without backup -> breaks when VJ201 sells out
            plan_json = json.dumps(
                {
                    "goal_summary": "Đặt vé sáng rẻ nhất SGN->DAD",
                    "estimated_calls": 4,
                    "steps": [
                        {
                            "step_id": 1,
                            "description": "Tìm chuyến bay SGN->DAD",
                            "expected_tool": "search_flights",
                            "args_hint": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        },
                        {
                            "step_id": 2,
                            "description": "Kiểm tra ghế chuyến rẻ nhất",
                            "expected_tool": "check_seat",
                            "args_hint": {},
                        },
                        {
                            "step_id": 3,
                            "description": "Giữ ghế",
                            "expected_tool": "book_seat",
                            "args_hint": {},
                        },
                        {
                            "step_id": 4,
                            "description": "Thanh toán",
                            "expected_tool": "pay_booking",
                            "args_hint": {"payment_method": "card"},
                        },
                    ],
                },
                ensure_ascii=False,
            )
            return [
                AIMessage(content=plan_json),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_flights",
                            "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                            "id": "p1",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "check_seat", "args": {"flight_id": "VJ201"}, "id": "p2"}],
                ),
                AIMessage(content="Chuyến VJ201 đã hết ghế nên bước book_seat trong kế hoạch cố định không thể thực hiện."),
            ]
        core = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "s1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VJ201"}, "id": "s2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN114"}, "id": "s3"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN114",
                            "seat_number": "14A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "s4",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "s5",
                    }
                ],
            ),
        ]
    else:
        core = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_flights",
                        "args": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                        "id": "c1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "check_seat", "args": {"flight_id": "VN110"}, "id": "c2"}],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "book_seat",
                        "args": {
                            "flight_id": "VN110",
                            "seat_number": "12A",
                            "passenger_name": "Nguyen Van A",
                        },
                        "id": "c3",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "pay_booking",
                        "args": {"booking_code": "BK-0001", "payment_method": "card"},
                        "id": "c4",
                    }
                ],
            ),
        ]

    if pattern == "plan":
        plan_json = json.dumps(
            {
                "goal_summary": "Đặt vé bay sáng SGN->DAD",
                "estimated_calls": 4,
                "steps": [
                    {
                        "step_id": 1,
                        "description": "Tìm chuyến bay SGN->DAD",
                        "expected_tool": "search_flights",
                        "args_hint": {"origin": "SGN", "destination": "DAD", "date": "2026-10-07"},
                    },
                    {
                        "step_id": 2,
                        "description": "Kiểm tra ghế chuyến phù hợp",
                        "expected_tool": "check_seat",
                        "args_hint": {},
                    },
                    {
                        "step_id": 3,
                        "description": "Giữ ghế cho hành khách",
                        "expected_tool": "book_seat",
                        "args_hint": {},
                    },
                    {
                        "step_id": 4,
                        "description": "Thanh toán xác nhận vé",
                        "expected_tool": "pay_booking",
                        "args_hint": {"payment_method": "card"},
                    },
                ],
            },
            ensure_ascii=False,
        )
        return [AIMessage(content=plan_json), *core]

    if pattern == "hybrid":
        init_todo = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "write_todos",
                    "args": {
                        "todos": [
                            {"content": "Tìm chuyến bay sáng SGN->DAD", "status": "in_progress"},
                            {"content": "Kiểm tra ghế trống & hoàn hủy", "status": "pending"},
                            {"content": "Giữ ghế và thanh toán xác nhận", "status": "pending"},
                        ]
                    },
                    "id": "todo_0",
                }
            ],
        )
        if demo == "sellout":
            replan_todo = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_todos",
                        "args": {
                            "todos": [
                                {"content": "Tìm chuyến bay sáng SGN->DAD", "status": "completed"},
                                {"content": "VJ201 hết ghế -> Re-plan chuyển sang VN114", "status": "in_progress"},
                                {"content": "Giữ ghế VN114 và thanh toán", "status": "pending"},
                            ]
                        },
                        "id": "todo_replan",
                    }
                ],
            )
            return [init_todo, core[0], core[1], replan_todo, *core[2:]]
        return [init_todo, *core]

    return core


def run_pattern(
    pattern: PatternName,
    *,
    demo: str = "happy",
    mock: bool = False,
    interactive: bool = False,
    max_steps: int = 12,
) -> AgentRunResult:
    goal, sandbox, constraints = _build_demo_setup(demo)
    approver = InteractiveCLIApprover() if interactive else PolicyApprover(mode="stop_for_human")
    gate = PermissionGate(
        policy=PermissionPolicy(
            auto_approve_max_price=1_500_000,
            require_approval_for_non_refundable=True,
        ),
        approver=approver,
    )
    harness = FlightHarness(
        sandbox,
        constraints,
        permission_gate=gate,
        budget_limits=BudgetLimits(max_steps=max_steps),
    )

    if mock:
        model = create_chat_model(mock=True, mock_responses=_build_mock_responses(pattern, demo))
    else:
        settings = LLMSettings.from_env(require_key=True)
        model = create_chat_model(settings=settings, mock=False)

    if pattern == "scratch":
        agent = ReActScratchAgent(model, harness)
    elif pattern == "react":
        agent = ReActLangChainAgent(model, harness)
    elif pattern == "plan":
        agent = PlanThenExecuteAgent(model, harness)
    elif pattern == "hybrid":
        agent = HybridPlanReActAgent(model, harness)
    else:
        raise ValueError(f"Unsupported pattern: {pattern}")

    return agent.run(goal, scenario_id=f"demo_{demo}")


def _print_result(result: AgentRunResult, *, show_trace: bool) -> None:
    print("=" * 72)
    print(
        f"AGENT: {result.agent_name} | EXIT: {result.termination_reason.value} "
        f"(normal={result.is_normal_exit}) | VERIFIED_DONE: {result.verified_done}"
    )
    print(
        f"STATS: llm_calls={result.llm_calls} | tool_calls={result.tool_calls} | "
        f"tokens={result.total_usage.total_tokens:,} | time={result.elapsed_seconds:.2f}s"
    )
    print("-" * 72)
    print(result.final_answer)
    if show_trace:
        print()
        print(format_token_curve_table(result))
        print("\n--- TRACE EVENTS ---")
        for ev in result.trace:
            extra = ev.tool or ev.decision or ""
            print(
                f"[step={ev.step:02d} | {ev.event_type:<18} | prog={ev.progress}] "
                f"{extra} {ev.args or ''}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flight Booking Agent CLI (BTVN#3)")
    parser.add_argument(
        "--pattern",
        choices=["scratch", "react", "plan", "hybrid", "all"],
        default="react",
        help="Chọn mẫu thiết kế Agent để chạy (mặc định: react).",
    )
    parser.add_argument(
        "--demo",
        choices=["happy", "sellout", "hitl"],
        default="happy",
        help="Chọn kịch bản demo nhanh: happy | sellout (S2) | hitl (S4 Kết E).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy chế độ offline với ScriptedMockChatModel (0 tốn token).",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Bật chế độ hỏi xác nhận y/N trực tiếp trên terminal khi gặp Kết E.",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="In bảng đường cong token O(N^2) và nhật ký trace từng bước.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help="Trần số vòng gọi LLM tối đa (mặc định: 12).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patterns: list[PatternName] = (
        ["scratch", "react", "plan", "hybrid"] if args.pattern == "all" else [args.pattern]
    )
    for pat in patterns:
        result = run_pattern(
            pat,
            demo=args.demo,
            mock=args.mock,
            interactive=args.interactive,
            max_steps=args.max_steps,
        )
        _print_result(result, show_trace=args.show_trace)


if __name__ == "__main__":
    main()
