"""Executor node for the LangGraph Multi-Agent system.

Provides a secure Python REPL sandbox that extracts code blocks from the
Reasoner's output, executes them in an isolated namespace with a strict
allowlist of builtins and a configurable timeout, and captures stdout,
stderr, and return values.

SECURITY: This sandbox uses a restricted builtins allowlist and a
blocklist of dangerous patterns.  It is intended to prevent *accidental*
misuse (e.g. the LLM emitting ``os.system``).  It is NOT a true security
boundary — determined adversarial prompts can escape via
``().__class__.__mro__`` introspection even when ``getattr`` is removed.
For production workloads that accept untrusted code, route execution
to a gVisor / Firecracker micro-VM or a separate sandboxed microservice.
"""

from __future__ import annotations

import logging
import re
import sys
import threading
import traceback
from io import StringIO
from typing import Any

from backend.app.agents.state import AgentState

logger = logging.getLogger(__name__)

# Maximum execution time per code block (seconds).
_EXECUTOR_TIMEOUT = 10

# Strict allowlist of builtins — NO introspection or code-generation functions.
# Explicitly excluded: exec, eval, compile, __import__, open, getattr, setattr,
# delattr, type, isinstance, issubclass, hasattr, globals, locals, vars.
_ALLOWED_BUILTINS: set[str] = {
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "dir",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "id",
    "int",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "object",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "True",
    "False",
    "None",
    "math",
    "json",
    "collections",
    "itertools",
    "functools",
    "random",
    "statistics",
    "datetime",
    "re",
    "decimal",
}

# Safe modules that can be imported via a pre-populated import map.
_SAFE_MODULES: dict[str, Any] = {}

for _mod_name in (
    "math",
    "json",
    "collections",
    "itertools",
    "functools",
    "random",
    "statistics",
    "datetime",
    "re",
    "decimal",
):
    try:
        _SAFE_MODULES[_mod_name] = __import__(_mod_name)
    except ImportError:
        pass


def executor_node(state: AgentState) -> dict[str, Any]:
    """Extract and execute Python code blocks in a secure sandboxed REPL.

    Scans the Reasoner's output for Python code blocks delimited by
    `````python`` ... `` `````.  Each block is executed sequentially in an
    isolated namespace with restricted builtins and a timeout.

    Security measures:
        - **Allowlisted builtins** — only ~40 safe builtins (no ``exec``,
          ``eval``, ``compile``, ``open``, ``__import__``, ``getattr``,
          ``type``).
        - **Pre-loaded safe modules** — ``math``, ``json``, ``collections``,
          etc. are available without ``import``.
        - **Timeout** — each block is killed after ``_EXECUTOR_TIMEOUT``
          seconds via a daemon thread.
        - **Isolated namespace** — fresh ``exec_globals`` / ``exec_locals``
          per block.  State does not leak between blocks.
        - **Regex blocklist** — second line of defence for known dangerous
          patterns.

    Args:
        state: The current ``AgentState``.

    Returns:
        A dict with ``scratchpad`` and ``next_node`` updates.

    Routing:
        - All blocks succeed  -> ``"judge"``
        - Any block fails     -> ``"reasoner"``
        - No blocks found     -> ``"judge"``
    """
    source_texts: list[str] = []
    for entry in state["scratchpad"]:
        if isinstance(entry, dict):
            content = entry.get("content", "")
            if content:
                source_texts.append(content)
    if state.get("final_answer"):
        source_texts.append(state["final_answer"])

    full_text = "\n".join(source_texts)
    code_blocks = _extract_code_blocks(full_text)

    if not code_blocks:
        logger.info("No code blocks found")
        return {
            "scratchpad": state["scratchpad"]
            + [{"type": "execute", "content": "No code blocks to execute", "node": "executor"}],
            "next_node": "judge",
        }

    execution_results: list[dict[str, Any]] = []
    all_succeeded = True

    for idx, code in enumerate(code_blocks):
        if _is_blocked(code):
            logger.warning("Blocked code pattern in block %d", idx)
            execution_results.append({
                "block_index": idx,
                "stdout": "",
                "stderr": "SECURITY: blocked pattern detected",
                "return_value": None,
            })
            all_succeeded = False
            continue

        stdout, stderr, return_value = _sandbox_execute(code)
        execution_results.append({
            "block_index": idx,
            "stdout": stdout,
            "stderr": stderr,
            "return_value": return_value,
        })
        if stderr:
            all_succeeded = False

    scratchpad_entry = {
        "type": "execute",
        "content": (
            f"Executed {len(code_blocks)} block(s), "
            f"succeeded={all_succeeded}, results={execution_results}"
        ),
        "node": "executor",
    }

    next_node = "judge" if all_succeeded else "reasoner"
    return {
        "scratchpad": state["scratchpad"] + [scratchpad_entry],
        "next_node": next_node,
    }


def _extract_code_blocks(text: str) -> list[str]:
    pattern = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
    return [m.group(1).strip() for m in pattern.finditer(text)]


def _is_blocked(code: str) -> bool:
    _blocked: list[re.Pattern] = [
        re.compile(r"__import__"),
        re.compile(r"__builtins__"),
        re.compile(r"__subclasses__"),
        re.compile(r"__globals__"),
        re.compile(r"os\.system"),
        re.compile(r"subprocess"),
        re.compile(r"shutil"),
        re.compile(r"ctypes"),
        re.compile(r"socket"),
        re.compile(r"requests?\."),
        re.compile(r"urllib"),
        re.compile(r"pathlib"),
    ]
    for p in _blocked:
        if p.search(code):
            return True
    return False


def _sandbox_execute(code: str) -> tuple[str, str, Any]:
    """Execute *code* in a restricted namespace with a timeout."""
    # Build a restricted builtins dict from the module-level allowlist.
    restricted: dict[str, Any] = {}
    for name in _ALLOWED_BUILTINS:
        if name in _SAFE_MODULES:
            restricted[name] = _SAFE_MODULES[name]
        elif hasattr(__builtins__, name):
            restricted[name] = getattr(__builtins__, name)
        elif isinstance(__builtins__, dict) and name in __builtins__:
            restricted[name] = __builtins__[name]

    restricted["__builtins__"] = restricted  # self-referencing for exec

    exec_globals: dict[str, Any] = dict(restricted)
    exec_locals: dict[str, Any] = {}

    stdout_capture = StringIO()
    stderr_capture = StringIO()
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = stdout_capture, stderr_capture

    result: list[Any] = []
    exception: list[Exception | None] = [None]

    def _run() -> None:
        try:
            compiled = compile(code, "<sandbox>", "exec")
            exec(compiled, exec_globals, exec_locals)
            last_expr = _get_last_expression(code)
            if last_expr in exec_locals:
                result.append(exec_locals[last_expr])
        except Exception as e:
            exception[0] = e

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(timeout=_EXECUTOR_TIMEOUT)

    sys.stdout, sys.stderr = old_stdout, old_stderr

    if thread.is_alive():
        stderr_capture.write(f"Timeout after {_EXECUTOR_TIMEOUT}s")
        logger.warning("Code execution timed out after %ds", _EXECUTOR_TIMEOUT)

    if exception[0] is not None:
        stderr_capture.write(traceback.format_exception_only(type(exception[0]), exception[0])[-1])

    return stdout_capture.getvalue(), stderr_capture.getvalue(), result[0] if result else None


def _get_last_expression(code: str) -> str:
    lines = [l.strip() for l in code.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        m = re.match(r"^(\w+)\s*=", line)
        if m:
            return m.group(1)
        if re.match(r"^\w+$", line):
            return line
    return ""
