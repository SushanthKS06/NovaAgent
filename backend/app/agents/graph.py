"""NovaGraph: LangGraph StateGraph for the multi-agent reasoning system.

Builds a directed cyclic graph of 5 agent nodes with conditional edges
driven by ``next_node`` in ``AgentState``.  The iteration counter is
managed entirely within the graph state (incremented by the Judge node)
so the retry budget is correctly enforced regardless of looping depth.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Literal, Optional

from backend.app.agents.state import AgentState
from backend.app.agents.nodes.orchestrator import orchestrator_node
from backend.app.agents.nodes.retriever import retriever_node
from backend.app.agents.nodes.reasoner import reasoner_node
from backend.app.agents.nodes.executor import executor_node
from backend.app.agents.nodes.judge import judge_node

logger = logging.getLogger(__name__)

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.checkpoint.base import BaseCheckpointSaver
except ImportError:
    logger.warning("langgraph not installed; graph unavailable.")
    StateGraph = None  # type: ignore[assignment, used-before-def]
    END = "end"
    MemorySaver = None  # type: ignore[assignment]
    BaseCheckpointSaver = object  # type: ignore[misc]


_NODE_NAMES = ("orchestrator", "retriever", "reasoner", "executor", "judge")
# Nodes that use the LLM engine and therefore need async wrappers.
_LLM_NODES = {"orchestrator", "reasoner", "judge"}


def _route_next(
    state: AgentState,
) -> Literal["orchestrator", "retriever", "reasoner", "executor", "judge", "end"]:
    return state.get("next_node", "end")  # type: ignore[return-value]


def _build_path_map() -> dict[str, str]:
    """Derive ``path_map`` automatically from ``_NODE_NAMES``."""
    return {name: name for name in _NODE_NAMES} | {"end": END}


def _make_llm_node(node_fn: Callable, llm_engine: Any) -> Callable:
    """Wrap a node function so it receives the shared ``LLMEngine``.

    Args:
        node_fn: An async callable ``(state, llm_engine) -> dict``.
        llm_engine: The ``LLMEngine`` instance to inject.

    Returns:
        An async callable ``(state) -> dict`` suitable for LangGraph.
    """
    async def wrapped(state: AgentState) -> dict[str, Any]:
        return await node_fn(state, llm_engine=llm_engine)
    return wrapped


class NovaGraph:
    """Compiled LangGraph for the multi-agent reasoning system.

    Usage::

        graph = NovaGraph(llm_engine=my_engine).build()
        result = await graph.ainvoke("What is RAG?")
        print(result["final_answer"])
    """

    def __init__(
        self,
        llm_engine: Any = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        if StateGraph is None:
            raise RuntimeError("langgraph is required: pip install langgraph")

        self._llm_engine = llm_engine
        self._checkpointer = checkpointer or MemorySaver()
        self._graph: StateGraph | None = None
        self.app: Any = None

    def build(self) -> "NovaGraph":
        workflow = StateGraph(AgentState)

        node_map: dict[str, Callable] = {
            "orchestrator": orchestrator_node,
            "retriever": retriever_node,
            "reasoner": reasoner_node,
            "executor": executor_node,
            "judge": judge_node,
        }

        for name, func in node_map.items():
            if self._llm_engine and name in _LLM_NODES:
                workflow.add_node(name, _make_llm_node(func, self._llm_engine))
            else:
                workflow.add_node(name, func)

        workflow.set_entry_point("orchestrator")

        path_map = _build_path_map()
        for name in _NODE_NAMES:
            workflow.add_conditional_edges(name, _route_next, path_map)

        self.app = workflow.compile(checkpointer=self._checkpointer)
        self._graph = workflow
        logger.info("NovaGraph built with %d nodes", len(_NODE_NAMES))
        return self

    async def ainvoke(
        self,
        query: str,
        thread_id: str = "default",
        max_iterations: int = 10,
    ) -> dict[str, Any]:
        """Run the graph with the given query.

        The iteration counter lives in ``AgentState`` and is incremented
        by the Judge node on retry.  The ``max_iterations`` parameter here
        is a **safety** limit — if the graph exceeds this many node
        transitions, a ``ValueError`` is raised.
        """
        if self.app is None:
            raise RuntimeError("Call .build() before .ainvoke().")

        initial: AgentState = {
            "user_query": query,
            "current_task": "",
            "retrieved_docs": [],
            "scratchpad": [],
            "final_answer": None,
            "confidence_score": 0.0,
            "iteration": 0,
            "next_node": "orchestrator",
        }

        config = {"configurable": {"thread_id": thread_id}}
        transition_count = 0

        async for _ in self.app.astream(initial, config=config):
            transition_count += 1
            if transition_count > max_iterations:
                raise ValueError(
                    f"Graph exceeded {max_iterations} transitions. "
                    "Check node routing logic."
                )

        final = await self._get_state(thread_id)
        final["_transition_count"] = transition_count
        return final

    async def _get_state(self, thread_id: str) -> dict[str, Any]:
        try:
            from langgraph.checkpoint.base import CheckpointTuple

            t: CheckpointTuple | None = await self.app.aget_state(
                {"configurable": {"thread_id": thread_id}}
            )
            if t is not None and t.values:
                return dict(t.values)
        except Exception:
            logger.exception("Failed to read checkpoint")
        return {}

    def get_node_names(self) -> list[str]:
        return list(_NODE_NAMES)
