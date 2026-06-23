"""Unit tests for the Reasoner node and Chain-of-Thought prompt extraction.

Tests cover:
- CoT prompt formatting correctly interpolates ``current_task`` and
  ``retrieved_docs``.
- Variable extraction from different prompt templates.
- Routing decisions based on ``code_block`` and ``final_answer`` presence.
- Edge cases: empty docs, malformed LLM JSON, missing keys.
"""

from __future__ import annotations

import json
import re
from typing import Any
from unittest.mock import patch

import pytest

from backend.app.agents.nodes.reasoner import reasoner_node
from backend.app.utils.prompt_registry import get_prompt, PROMPT_REGISTRY
from backend.tests.conftest import make_agent_state


# ===================================================================
# CoT Prompt Variable Extraction
# ===================================================================


def extract_prompt_variables(prompt_template: str) -> set[str]:
    """Extract ``{variable}`` placeholders from a prompt template.

    Args:
        prompt_template: A string potentially containing ``{variable}``
            style placeholders.

    Returns:
        A set of variable names found in the template.
    """
    return set(re.findall(r"\{(\w+)\}", prompt_template))


class TestPromptVariableExtraction:
    """Verify that all prompt templates have the expected variables."""

    EXPECTED_VARIABLES: dict[str, set[str]] = {
        "orchestrator": {"user_query", "scratchpad"},
        "retriever": {"current_task"},
        "reasoner": {"current_task", "retrieved_docs", "scratchpad"},
        "executor": set(),  # executor prompt has no format vars
        "judge": {"user_query", "final_answer", "retrieved_docs", "scratchpad", "iteration"},
    }

    @pytest.mark.parametrize("agent_name", ["orchestrator", "retriever", "reasoner", "judge"])
    def test_prompt_variables_match(self, agent_name: str) -> None:
        """Each prompt version must contain the expected format variables."""
        versions = PROMPT_REGISTRY.get(agent_name, {})
        assert versions, f"No prompts found for agent '{agent_name}'"

        for version, template in versions.items():
            found = extract_prompt_variables(template)
            expected = self.EXPECTED_VARIABLES.get(agent_name, set())
            assert found == expected, (
                f"{agent_name}/{version}: expected variables {expected}, "
                f"got {found}"
            )


class TestCoTPromptFormatting:
    """Test that the CoT prompt formats correctly with real data."""

    def test_reasoner_prompt_contains_task_and_docs(self) -> None:
        """Formatted prompt should contain the current_task and retrieved_docs."""
        prompt = get_prompt("reasoner", "v2")
        formatted = prompt.format(
            current_task="Explain quantum entanglement",
            retrieved_docs=json.dumps([
                {"content": "Quantum entanglement is...", "source": "wiki", "relevance_score": 0.9}
            ]),
            scratchpad=json.dumps([{"type": "orchestrate", "content": "Task created", "node": "orchestrator"}]),
        )
        assert "Explain quantum entanglement" in formatted
        assert "Quantum entanglement is..." in formatted
        assert "orchestrate" in formatted

    def test_judge_prompt_contains_all_fields(self) -> None:
        """Judge prompt should contain user_query, final_answer, retrieved_docs, scratchpad."""
        prompt = get_prompt("judge", "v2")
        formatted = prompt.format(
            user_query="What is 2+2?",
            final_answer="4",
            retrieved_docs=json.dumps([]),
            scratchpad=json.dumps([]),
            iteration=1,
        )
        assert "What is 2+2?" in formatted
        assert "4" in formatted

    def test_orchestrator_prompt_contains_query_and_scratchpad(self) -> None:
        """Orchestrator prompt should show the user query and prior scratchpad."""
        prompt = get_prompt("orchestrator", "v2")
        formatted = prompt.format(
            user_query="How does gravity work?",
            scratchpad=str([]),
        )
        assert "How does gravity work?" in formatted


# ===================================================================
# Reasoner Node Routing Tests
# ===================================================================


class TestReasonerNodeRouting:
    """Test that ``reasoner_node`` routes correctly based on simulated LLM output."""

    @pytest.mark.asyncio
    async def test_routes_to_judge_when_final_answer_present(self) -> None:
        """If LLM returns a ``final_answer`` with no code, route to ``judge``."""
        state = make_agent_state(
            current_task="Summarize the retrieved documents",
        )
        result = await reasoner_node(state)
        assert result["next_node"] == "judge"
        assert result["final_answer"] is not None

    @pytest.mark.asyncio
    async def test_routes_to_executor_when_code_block_present(self) -> None:
        """If LLM returns a ``code_block``, route to ``executor``."""
        state = make_agent_state(
            current_task="Write a Python function to implement sorting",
        )

        result = await reasoner_node(state)
        assert result["next_node"] == "executor"

    @pytest.mark.asyncio
    async def test_routes_to_retriever_when_no_docs(self) -> None:
        """If LLM returns empty content, route to ``retriever`` for more info."""
        from unittest.mock import patch
        import backend.app.agents.nodes.reasoner as reason_mod

        empty_response = json.dumps({
            "scratchpad_entry": "",
            "code_block": "",
            "final_answer": "",
            "next_node": "retriever",
        })

        with patch.object(reason_mod, "_simulate_reasoner_llm", return_value=empty_response):
            state = make_agent_state(
                current_task="Some unknown topic",
                retrieved_docs=[],
            )
            result = await reasoner_node(state)
            assert result["next_node"] == "retriever"

    @pytest.mark.asyncio
    async def test_routes_to_judge_on_malformed_llm_json(self) -> None:
        """If LLM returns invalid JSON, route to ``judge`` as a fallback."""
        from unittest.mock import patch
        import backend.app.agents.nodes.reasoner as reason_mod

        with patch.object(reason_mod, "_simulate_reasoner_llm", return_value="not json at all"):
            state = make_agent_state(current_task="Anything")
            result = await reasoner_node(state)
            assert result["next_node"] == "judge"
            assert "LLM parse error" in result["scratchpad"][-1]["content"]

    @pytest.mark.asyncio
    async def test_scratchpad_appended_with_reasoning(self) -> None:
        """Each call to reasoner_node should append one scratchpad entry."""
        state = make_agent_state(current_task="Think about this")
        initial_len = len(state["scratchpad"])
        result = await reasoner_node(state)
        assert len(result["scratchpad"]) == initial_len + 1
        assert result["scratchpad"][-1]["node"] == "reasoner"


# ===================================================================
# Prompt Variable Interpolation Verification
# ===================================================================


class TestPromptVariableInterpolation:
    """Verify that the prompt registry templates can be formatted
    without KeyError or missing values."""

    def test_all_prompts_format_with_minimal_data(self) -> None:
        """Every prompt template must format without error using default data."""
        defaults: dict[str, dict[str, Any]] = {
            "orchestrator": {"user_query": "test", "scratchpad": "[]"},
            "retriever": {"current_task": "test"},
            "reasoner": {
                "current_task": "test",
                "retrieved_docs": "[]",
                "scratchpad": "[]",
            },
            "executor": {},  # no format vars
            "judge": {
                "user_query": "test",
                "final_answer": "test",
                "retrieved_docs": "[]",
                "scratchpad": "[]",
                "iteration": 0,
            },
        }

        for agent_name, kwargs in defaults.items():
            prompt = get_prompt(agent_name)
            try:
                formatted = prompt.format(**kwargs)
                assert isinstance(formatted, str) and len(formatted) > 0
            except KeyError as e:
                pytest.fail(
                    f"Missing format key '{e}' for agent '{agent_name}'. "
                    f"Expected keys: {set(kwargs.keys())}"
                )

    def test_prompt_registry_all_versions_accessible(self) -> None:
        """All registered prompt versions are retrievable via ``get_prompt``."""
        for agent_name, versions in PROMPT_REGISTRY.items():
            for version in versions:
                prompt = get_prompt(agent_name, version)
                assert prompt is not None
                assert len(prompt) > 10

    def test_default_versions_not_empty(self) -> None:
        """DEFAULT_VERSIONS should have entries for all agents."""
        from backend.app.utils.prompt_registry import DEFAULT_VERSIONS

        for agent in PROMPT_REGISTRY:
            assert agent in DEFAULT_VERSIONS, (
                f"Agent '{agent}' missing from DEFAULT_VERSIONS"
            )
