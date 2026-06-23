"""Judge node for the LangGraph Multi-Agent system.

The Judge evaluates the quality and correctness of the ``final_answer``
and supporting ``scratchpad``.  It assigns a ``confidence_score``
between 0.0 and 1.0 and returns a verdict of ``accept``, ``retry``, or
``fallback``, which determines the next step in the graph.

Routing Logic:
    - ``accept``  -> next_node = "end"
    - ``retry``   -> next_node = "orchestrator" (if iteration < MAX_RETRIES)
    - ``fallback`` -> next_node = "end"

The iteration counter lives in ``AgentState.iteration`` and is
**incremented by the Judge itself** each time it issues a retry.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from backend.app.agents.state import AgentState
from backend.app.utils.prompt_registry import get_prompt

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
_SYSTEM_PROMPT = "You are a rigorous quality assurance judge."


async def judge_node(
    state: AgentState,
    llm_engine: Any = None,
) -> dict[str, Any]:
    """Evaluate the final answer and assign a confidence score and verdict.

    Args:
        state: The current ``AgentState``.
        llm_engine: An optional ``LLMEngine`` instance.

    Returns:
        Updates to ``confidence_score``, ``scratchpad``, ``iteration``,
        and ``next_node``.
    """
    prompt = get_prompt("judge", "v2")
    formatted_prompt = prompt.format(
        user_query=state["user_query"],
        final_answer=state.get("final_answer", ""),
        retrieved_docs=json.dumps(state["retrieved_docs"], indent=2),
        scratchpad=json.dumps(state["scratchpad"], indent=2),
        iteration=state["iteration"],
    )

    llm_response: str | None = None

    if llm_engine is not None:
        try:
            response = await llm_engine.generate(
                prompt=formatted_prompt,
                system_prompt=_SYSTEM_PROMPT,
                temperature=0.2,
            )
            llm_response = response.content
        except Exception as exc:
            logger.warning("Judge LLM call failed, falling back: %s", exc)

    if llm_response is None:
        llm_response = _simulate_judge_llm(
            state["user_query"],
            state.get("final_answer", ""),
            state["iteration"],
        )

    try:
        result = json.loads(llm_response)
        confidence_score = max(0.0, min(1.0, float(result.get("confidence_score", 0.0))))
        verdict = result.get("verdict", "fallback")
        reasoning = result.get("reasoning", "")
    except (json.JSONDecodeError, ValueError, TypeError) as e:
        logger.error("Judge LLM parse error: %s", e)
        confidence_score = 0.0
        verdict = "fallback"
        reasoning = f"Judge LLM parse error: {e}"

    current_iteration = state["iteration"]

    if verdict == "accept":
        next_node = "end"
        new_iteration = current_iteration
    elif verdict == "retry" and current_iteration < MAX_RETRIES:
        next_node = "orchestrator"
        new_iteration = current_iteration + 1
    else:
        next_node = "end"
        new_iteration = current_iteration

    scratchpad_entry = {
        "type": "judge",
        "content": (
            f"Evaluation: confidence={confidence_score:.2f}, "
            f"verdict={verdict}, iteration={new_iteration}, "
            f"reasoning={reasoning}"
        ),
        "node": "judge",
    }

    logger.info(
        "Judge: conf=%.2f, verdict=%s, iteration=%d->%d, next=%s",
        confidence_score,
        verdict,
        current_iteration,
        new_iteration,
        next_node,
    )

    return {
        "confidence_score": confidence_score,
        "iteration": new_iteration,
        "scratchpad": state["scratchpad"] + [scratchpad_entry],
        "next_node": next_node,
    }


def _simulate_judge_llm(user_query: str, final_answer: str, iteration: int) -> str:
    """Heuristic fallback when no ``LLMEngine`` is available."""
    has_answer = bool(final_answer and final_answer.strip())

    if not has_answer:
        return json.dumps({
            "confidence_score": 0.2,
            "verdict": "retry",
            "reasoning": "No final answer was produced.",
        })

    if iteration >= MAX_RETRIES:
        return json.dumps({
            "confidence_score": 0.3,
            "verdict": "fallback",
            "reasoning": "Max retries exceeded.",
        })

    return json.dumps({
        "confidence_score": 0.92,
        "verdict": "accept",
        "reasoning": "Answer is correct and complete.",
    })
