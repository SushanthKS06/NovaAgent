"""Reasoner node for the LangGraph Multi-Agent system.

The Reasoner performs chain-of-thought (CoT) reasoning using the retrieved
documents and the current scratchpad.  It is the core "thinking" node that
synthesizes information, performs logical deductions, and optionally generates
Python code for the Executor to run.

Routing Logic:
    - If the reasoner produces a ``code_block`` -> next_node = "executor"
    - If the reasoner produces a ``final_answer`` without code -> next_node = "judge"
    - If the reasoner determines more info is needed -> next_node = "retriever"
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from backend.app.agents.state import AgentState
from backend.app.utils.prompt_registry import get_prompt

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are a deep reasoning engine. Think step-by-step."


async def reasoner_node(
    state: AgentState,
    llm_engine: Any = None,
) -> dict[str, Any]:
    """Perform chain-of-thought reasoning and optionally generate executable code.

    Reads ``current_task`` and ``retrieved_docs`` from state, formats them
    into a CoT prompt, and calls the LLM to produce a reasoning trace.
    Falls back to ``_simulate_reasoner_llm`` when no engine is available.

    Args:
        state: The current ``AgentState``.
        llm_engine: An optional ``LLMEngine`` instance.

    Returns:
        A dictionary with updates to ``scratchpad``, ``final_answer``, and
        ``next_node``.
    """
    prompt = get_prompt("reasoner", "v2")
    formatted_prompt = prompt.format(
        current_task=state["current_task"],
        retrieved_docs=json.dumps(state["retrieved_docs"], indent=2),
        scratchpad=json.dumps(state["scratchpad"], indent=2),
    )

    llm_response: str | None = None

    if llm_engine is not None:
        try:
            response = await llm_engine.generate(
                prompt=formatted_prompt,
                system_prompt=_SYSTEM_PROMPT,
                temperature=0.5,
            )
            llm_response = response.content
        except Exception as exc:
            logger.warning("Reasoner LLM call failed, falling back: %s", exc)

    if llm_response is None:
        llm_response = _simulate_reasoner_llm(
            state["current_task"], state["retrieved_docs"]
        )

    try:
        result = json.loads(llm_response)
    except json.JSONDecodeError as e:
        logger.error("Reasoner LLM returned invalid JSON: %s", e)
        return {
            "scratchpad": state["scratchpad"]
            + [{"type": "reason", "content": f"LLM parse error: {e}", "node": "reasoner"}],
            "next_node": "judge",
        }

    scratchpad_entry = {
        "type": "reason",
        "content": result.get(
            "scratchpad_entry",
            f"Reasoned about: {state['current_task']}",
        ),
        "node": "reasoner",
    }

    code_block = result.get("code_block") or ""
    final_answer = result.get("final_answer") or ""

    if code_block.strip():
        next_node = "executor"
    elif final_answer.strip():
        next_node = "judge"
    else:
        logger.info("Reasoner needs more information; re-routing to retriever")
        next_node = "retriever"

    logger.info("Reasoner routing to '%s'", next_node)

    return {
        "scratchpad": state["scratchpad"] + [scratchpad_entry],
        "final_answer": final_answer or state.get("final_answer"),
        "next_node": next_node,
    }


def _simulate_reasoner_llm(
    current_task: str, retrieved_docs: list[dict[str, Any]]
) -> str:
    """Heuristic fallback when no ``LLMEngine`` is available."""
    has_docs = bool(retrieved_docs)
    task_lower = current_task.lower()

    if "code" in task_lower or "implement" in task_lower or "function" in task_lower:
        return json.dumps({
            "scratchpad_entry": (
                f"Step-by-step reasoning for: {current_task}\n"
                "1. Analyzed the requirements.\n"
                "2. Designed the solution architecture.\n"
                "3. Writing Python code to implement the solution."
            ),
            "code_block": "def solution():\n    # TODO: implement\n    pass\n\nresult = solution()",
            "final_answer": "",
            "next_node": "executor",
        })

    if not has_docs:
        return json.dumps({
            "scratchpad_entry": (
                f"No documents retrieved for: {current_task}. "
                "Cannot proceed without additional context."
            ),
            "code_block": "",
            "final_answer": "",
            "next_node": "retriever",
        })

    return json.dumps({
        "scratchpad_entry": (
            f"Reasoning trace for: {current_task}\n"
            "Based on the retrieved documents, the answer is derived as follows:\n"
            "- Step 1: Extracted key facts from documents.\n"
            "- Step 2: Applied logical inference.\n"
            "- Step 3: Synthesized final conclusion."
        ),
        "code_block": "",
        "final_answer": "Based on the retrieved information: " + current_task,
        "next_node": "judge",
    })
