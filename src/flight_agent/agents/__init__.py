"""Agent implementations: ReAct (Scratch & LangChain 1.x), Plan-then-Execute, Hybrid."""

from flight_agent.agents.hybrid_agent import HybridPlanReActAgent
from flight_agent.agents.middleware import FlightHarnessMiddleware
from flight_agent.agents.plan_execute import BookingPlan, PlanStep, PlanThenExecuteAgent
from flight_agent.agents.prompts import (
    build_base_system_prompt,
    format_confirmed_bookings_summary,
    format_token_curve_table,
)
from flight_agent.agents.react_langchain import ReActLangChainAgent
from flight_agent.agents.react_scratch import ReActScratchAgent

__all__ = [
    "BookingPlan",
    "FlightHarnessMiddleware",
    "HybridPlanReActAgent",
    "PlanStep",
    "PlanThenExecuteAgent",
    "ReActLangChainAgent",
    "ReActScratchAgent",
    "build_base_system_prompt",
    "format_confirmed_bookings_summary",
    "format_token_curve_table",
]
