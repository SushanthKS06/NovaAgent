"""AgentState definition for the LangGraph Multi-Agent System.

This module defines the shared state schema that flows through all agent nodes
in the graph. The state is a TypedDict to ensure type safety and IDE support
while maintaining mutability across node transitions.
"""

from typing import TypedDict, List, Optional, Any, Literal


class AgentState(TypedDict):
    """Shared state for the multi-agent reasoning system.

    Attributes:
        user_query: The original user query/question that initiated the workflow.
        current_task: The current sub-task being processed by the active node.
            Updated by the Orchestrator during task decomposition.
        retrieved_docs: List of document chunks retrieved from the knowledge base.
            Populated by the Retriever node, consumed by the Reasoner.
        scratchpad: A list of intermediate reasoning steps, code executions,
            and observations. Acts as the working memory for the agent.
            Each entry is a dict with keys: 'type', 'content', 'node', 'timestamp'.
        final_answer: The synthesized final answer to the user query.
            Populated by the Reasoner or Executor, validated by the Judge.
        confidence_score: Float between 0.0 and 1.0 representing the Judge's
            confidence in the correctness and completeness of final_answer.
        iteration: Current iteration count for the reasoning loop.
            Used to prevent infinite loops and track retry attempts.
        next_node: The name of the next node to execute in the graph.
            Values: 'orchestrator', 'retriever', 'reasoner', 'executor', 'judge', 'end'.
            Set by each node to control routing.
    """

    user_query: str
    current_task: str
    retrieved_docs: List[dict]
    scratchpad: List[dict]
    final_answer: Optional[str]
    confidence_score: float
    iteration: int
    next_node: Literal[
        "orchestrator", "retriever", "reasoner", "executor", "judge", "end"
    ]