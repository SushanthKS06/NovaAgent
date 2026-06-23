"""Orchestrator node for the LangGraph Multi-Agent system.

The Orchestrator is the entry point of the graph. It receives the raw user
query, decomposes it into structured sub-tasks via LLM call, and decides
which node should execute first.

Routing Logic:
    - If the first sub-task type is ``retrieve``  -> next_node = "retriever"
    - If the first sub-task type is ``reason``    -> next_node = "reasoner"
    - If the first sub-task type is ``execute``   -> next_node = "executor"
    - If no sub-tasks can be determined           -> next_node = "judge" (fallback)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, Optional

from backend.app.agents.state import AgentState
from backend.app.utils.prompt_registry import get_prompt

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are a senior task orchestrator for a multi-agent reasoning system."


async def orchestrator_node(
    state: AgentState,
    llm_engine: Any = None,
) -> dict[str, Any]:
    """Decompose the user query into sub-tasks and select the next active node.

    Uses an LLM call (via ``llm_engine.generate``) with a prompt template to
    analyse the user query and produce structured sub-tasks.  Falls back to
    the heuristic ``_simulate_orchestrator_llm`` when no engine is available.

    Args:
        state: The current ``AgentState``.
        llm_engine: An optional ``LLMEngine`` instance.  When provided,
            ``generate()`` is called instead of the simulated heuristic.

    Returns:
        A dictionary with updates to ``current_task``, ``scratchpad``, and
        ``next_node``.
    """
    prompt = get_prompt("orchestrator", "v2")

    formatted_prompt = prompt.format(
        user_query=state["user_query"],
        scratchpad=str(state["scratchpad"]),
    )

    llm_response: str | None = None

    if llm_engine is not None:
        try:
            response = await llm_engine.generate(
                prompt=formatted_prompt,
                system_prompt=_SYSTEM_PROMPT,
                temperature=0.3,
            )
            llm_response = response.content
        except Exception as exc:
            logger.warning("Orchestrator LLM call failed, falling back: %s", exc)

    if llm_response is None:
        llm_response = _simulate_orchestrator_llm(state["user_query"])

    try:
        result = json.loads(llm_response)
        sub_tasks = result.get("sub_tasks", [])
        if not sub_tasks:
            raise ValueError("No sub-tasks returned.")
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning("Orchestrator LLM returned invalid JSON: %s", e)
        return {
            "current_task": "",
            "scratchpad": state["scratchpad"]
            + [{"type": "orchestrate", "content": "Failed to parse sub-tasks", "node": "orchestrator"}],
            "next_node": "judge",
        }

    first_task = sub_tasks[0]
    task_type = first_task["type"]

    type_to_node: dict[str, Literal["retriever", "reasoner", "executor"]] = {
        "retrieve": "retriever",
        "reason": "reasoner",
        "execute": "executor",
    }
    next_node = type_to_node.get(task_type, "judge")

    scratchpad_entry = {
        "type": "orchestrate",
        "content": f"Decomposed query into {len(sub_tasks)} sub-tasks. "
        f"First task: {first_task['task']} (type={task_type})",
        "node": "orchestrator",
    }

    logger.info(
        "Orchestrator routed to '%s' with task: %s", next_node, first_task["task"]
    )

    return {
        "current_task": first_task["task"],
        "scratchpad": state["scratchpad"] + [scratchpad_entry],
        "next_node": next_node,
    }


def _simulate_orchestrator_llm(user_query: str) -> str:
    """Heuristic fallback when no ``LLMEngine`` is available."""
    query_lower = user_query.lower()

    if any(kw in query_lower for kw in ("search", "find", "look up", "retrieve", "document", "knowledge")):
        return json.dumps({
            "sub_tasks": [
                {"task": f"Retrieve relevant information about: {user_query}", "type": "retrieve"},
                {"task": "Synthesize retrieved information into a coherent answer", "type": "reason"},
            ],
            "next_node": "retriever",
        })
    elif any(kw in query_lower for kw in ("calculate", "compute", "code", "script", "function", "implement")):
        return json.dumps({
            "sub_tasks": [
                {"task": f"Write code to: {user_query}", "type": "execute"},
                {"task": "Verify the output of the code execution", "type": "judge"},
            ],
            "next_node": "executor",
        })
    else:
        return json.dumps({
            "sub_tasks": [
                {"task": f"Reason step-by-step about: {user_query}", "type": "reason"},
            ],
            "next_node": "reasoner",
        })
