"""Unit and smoke tests for Phase 0 (`flight_agent.config`)."""

from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from flight_agent.config import (
    LLMSettings,
    ScriptedMockChatModel,
    TokenUsage,
    create_chat_model,
    extract_reasoning_and_clean,
    extract_usage,
    invoke_with_retry,
    is_transient_llm_error,
)


def test_extract_reasoning_and_clean_handles_think_tags_and_reasoning_content() -> None:
    msg = AIMessage(
        content="<think>Kiem tra gio bay truoc 12:00</think>\nChon chuyen VN110.",
        additional_kwargs={"reasoning_content": "Extra server reasoning"},
    )
    reasoning, cleaned = extract_reasoning_and_clean(msg)
    assert cleaned == "Chon chuyen VN110."
    assert reasoning is not None
    assert "Extra server reasoning" in reasoning
    assert "Kiem tra gio bay truoc 12:00" in reasoning


def test_extract_reasoning_handles_structured_content_blocks() -> None:
    msg = AIMessage(
        content=[
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Checking morning flights"}],
                "encrypted_content": "gAAAAAB_secret_blob",
            },
            {"type": "function_call", "name": "search_flights", "arguments": "{}"},
            {"type": "text", "text": "Dang tim chuyen bay phu hop."},
        ]
    )
    reasoning, cleaned = extract_reasoning_and_clean(msg)
    assert reasoning == "Checking morning flights"
    assert cleaned == "Dang tim chuyen bay phu hop."
    assert "gAAAAAB_secret_blob" not in cleaned


def test_invoke_with_retry_retries_transient_502_and_stops_on_401() -> None:
    attempts = {"count": 0}
    sleeps: list[float] = []

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("<html><title>502 Bad Gateway</title></html>")
        return "ok"

    result = invoke_with_retry(
        flaky_call,
        max_retries=3,
        base_delay_seconds=1.0,
        sleep_fn=sleeps.append,
    )
    assert result == "ok"
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]

    class AuthError(Exception):
        status_code = 401

    assert not is_transient_llm_error(AuthError("Invalid key"))
    with pytest.raises(AuthError):
        invoke_with_retry(
            lambda: (_ for _ in ()).throw(AuthError("Invalid key")),
            max_retries=3,
            sleep_fn=sleeps.append,
        )


def test_scripted_mock_works_with_bind_tools_and_create_agent() -> None:
    @tool
    def echo_airport(code: str) -> str:
        """Return uppercase airport code."""
        return f'{{"status": "ok", "airport": "{code.upper()}"}}'

    mock_model = create_chat_model(
        mock=True,
        mock_responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "echo_airport", "args": {"code": "sgn"}, "id": "call_1"}],
            ),
            AIMessage(content="San bay hop le: SGN."),
        ],
    )
    assert isinstance(mock_model, ScriptedMockChatModel)

    agent = create_agent(model=mock_model, tools=[echo_airport])
    out = agent.invoke({"messages": [HumanMessage(content="Kiem tra ma sgn")]})

    assert mock_model.call_count == 2
    final_msg = out["messages"][-1]
    assert isinstance(final_msg, AIMessage)
    assert "SGN" in final_msg.content

    usage_turn1 = extract_usage(out["messages"][1])
    usage_turn2 = extract_usage(final_msg)
    assert usage_turn1.input_tokens > 0
    assert usage_turn2.input_tokens > usage_turn1.input_tokens


def test_settings_cost_estimation() -> None:
    settings = LLMSettings(
        api_key="dummy",
        model="gpt-6.3-astra",
        input_cost_per_1m_usd=0.50,
        output_cost_per_1m_usd=2.00,
    )
    cost = settings.estimate_cost_usd(
        TokenUsage(input_tokens=10_000, output_tokens=2_000, total_tokens=12_000)
    )
    assert cost == pytest.approx(0.009, rel=1e-4)
