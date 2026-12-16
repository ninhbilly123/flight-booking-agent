"""Pattern 1: ReAct Agent built with LangChain 1.x `create_agent` + `FlightHarnessMiddleware`.

Follows Section 02.5 of the lecture:
- Uses `langchain.agents.create_agent`
- Combines custom `FlightHarnessMiddleware` (5-layer Harness checklist) with built-in
  `ModelCallLimitMiddleware` as the final safety rail.
"""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from flight_agent.agents.middleware import FlightHarnessMiddleware
from flight_agent.agents.prompts import (
    build_base_system_prompt,
    format_confirmed_bookings_summary,
)
from flight_agent.config import extract_reasoning_and_clean
from flight_agent.harness.checklist import AgentRunResult, FlightHarness, TerminationReason
from flight_agent.tools import create_flight_tools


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
