#!/usr/bin/env python3
"""
COBOL Documentation Pipeline using RLM's REPL Pattern + Claude Agent SDK.

Implements the Recursive Language Model pattern: a root LLM drives a multi-turn
conversation via ClaudeSDKClient, writes Python code in a REPL environment, and
calls sub-LLMs via llm_query() using claude_agent_sdk.query() for one-shot calls.

- Root LLM: ClaudeSDKClient (multi-turn session with native turn boundaries)
- Sub-LLMs: claude_agent_sdk.query() (one-shot calls from within REPL code)

Usage:
    python demo/pipeline.py --config demo/pipeline-config.yaml
"""

import argparse
import asyncio
import io
import json
import os
import re
import sys
import textwrap
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import yaml

try:
    from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions,
                                  ClaudeSDKClient, ResultMessage, TextBlock,
                                  query)
except ImportError:
    print(
        "ERROR: claude-agent-sdk not installed.\n"
        "  Install with: pip install claude-agent-sdk\n"
        "  Also ensure Claude Code CLI is installed: npm install -g @anthropic-ai/claude-code"
    )
    sys.exit(1)

# Default config path (relative to this script)
DEFAULT_CONFIG = Path(__file__).resolve().parent / "pipeline-config.yaml"

# All built-in tools to disallow for pure LLM calls
DISALLOWED_TOOLS = [
    "Bash", "Edit", "Read", "Write", "Glob", "Grep", "NotebookEdit",
    "WebFetch", "WebSearch", "TodoWrite", "BashOutput", "KillBash",
    "ExitPlanMode", "ListMcpResources", "ReadMcpResource", "Task",
    "AskUserQuestion",
]


# =============================================================================
# Safe Builtins (from rlm/environments/local_repl.py)
# =============================================================================

_SAFE_BUILTINS = {
    # Core types and functions
    "print": print,
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "list": list,
    "dict": dict,
    "set": set,
    "tuple": tuple,
    "bool": bool,
    "type": type,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "enumerate": enumerate,
    "zip": zip,
    "map": map,
    "filter": filter,
    "sorted": sorted,
    "reversed": reversed,
    "range": range,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "any": any,
    "all": all,
    "pow": pow,
    "divmod": divmod,
    "chr": chr,
    "ord": ord,
    "hex": hex,
    "bin": bin,
    "oct": oct,
    "repr": repr,
    "ascii": ascii,
    "format": format,
    "hash": hash,
    "id": id,
    "iter": iter,
    "next": next,
    "slice": slice,
    "callable": callable,
    "hasattr": hasattr,
    "getattr": getattr,
    "setattr": setattr,
    "delattr": delattr,
    "dir": dir,
    "vars": vars,
    "bytes": bytes,
    "bytearray": bytearray,
    "memoryview": memoryview,
    "complex": complex,
    "object": object,
    "super": super,
    "property": property,
    "staticmethod": staticmethod,
    "classmethod": classmethod,
    "__import__": __import__,
    "open": open,
    # Exceptions
    "Exception": Exception,
    "BaseException": BaseException,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "AttributeError": AttributeError,
    "FileNotFoundError": FileNotFoundError,
    "OSError": OSError,
    "IOError": IOError,
    "RuntimeError": RuntimeError,
    "NameError": NameError,
    "ImportError": ImportError,
    "StopIteration": StopIteration,
    "AssertionError": AssertionError,
    "NotImplementedError": NotImplementedError,
    "ArithmeticError": ArithmeticError,
    "LookupError": LookupError,
    "Warning": Warning,
    # Blocked
    "input": None,
    "eval": None,
    "exec": None,
    "compile": None,
    "globals": None,
    "locals": None,
}


# =============================================================================
# Configuration loading
# =============================================================================


def resolve_path(path_str: str, base_dir: Path) -> Path:
    """Resolve a path string, expanding ~ and making relative paths relative to base_dir."""
    p = Path(os.path.expanduser(path_str))
    if not p.is_absolute():
        p = base_dir / p
    return p.resolve()


def load_config(config_path: Path) -> dict:
    """Load and validate pipeline configuration from YAML."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_dir = config_path.resolve().parent

    inputs = cfg.get("inputs", {})
    resolved = {
        "program_name": cfg.get("program_name", "UNKNOWN"),
        "source_file": cfg.get("source_file", ""),
        "template_path": resolve_path(inputs.get("template", ""), base_dir),
        "code_explanation_path": resolve_path(inputs.get("code_explanation", ""), base_dir),
        "output_dir": resolve_path(cfg.get("output", {}).get("directory", "./output"), base_dir),
        "log_dir": resolve_path(cfg.get("output", {}).get("log_dir", "./logs"), base_dir),
    }

    # Metadata: resolve all user-supplied name→path pairs dynamically
    raw_metadata = inputs.get("metadata", {}) or {}
    metadata_paths: dict[str, Path] = {}
    for name, path_str in raw_metadata.items():
        if path_str:  # skip empty/null values
            metadata_paths[name] = resolve_path(str(path_str), base_dir)
    resolved["metadata_paths"] = metadata_paths

    # LLM settings
    llm_cfg = cfg.get("llm", {})
    resolved["llm"] = {
        "root_model": llm_cfg.get("root_model", "claude-sonnet-4-20250514"),
        "sub_model": llm_cfg.get("sub_model", "claude-sonnet-4-20250514"),
        "max_output_tokens": llm_cfg.get("max_output_tokens", 16384),
        "max_thinking_tokens": llm_cfg.get("max_thinking_tokens", 0),
        "max_iterations": llm_cfg.get("max_iterations", 15),
    }

    # PageIndex settings (Step 1: pre-process code_explanation into tree)
    pi_cfg = cfg.get("pageindex", {})
    resolved["pageindex"] = {
        "enabled": pi_cfg.get("enabled", True),
        "mode": pi_cfg.get("mode", "extract"),  # "extract" (zero-LLM) or "llm"
        "model": pi_cfg.get("model", llm_cfg.get("sub_model", "claude-sonnet-4-20250514")),
        "concurrency": pi_cfg.get("concurrency", None),  # None = cpu_count
        "thinning": pi_cfg.get("thinning", False),
        "min_token_threshold": pi_cfg.get("min_token_threshold", 500),
        "include_text": pi_cfg.get("include_text", True),
        "regenerate": pi_cfg.get("regenerate", False),  # force regeneration even if file exists
    }

    # If page_index path not explicitly set, auto-derive from output_dir
    if "page_index" not in metadata_paths and pi_cfg.get("enabled", True):
        code_exp_path = resolved["code_explanation_path"]
        pi_output = resolved["output_dir"] / f"{code_exp_path.stem}.pageindex.json"
        metadata_paths["page_index"] = pi_output
        resolved["metadata_paths"] = metadata_paths

    # Cross-references: if path is a directory, defer per-file resolution until source_file
    # is known (after page_index). Stash the dir separately and remove from metadata_paths.
    if "cross_references" in metadata_paths:
        xr_path = metadata_paths["cross_references"]
        if xr_path.is_dir():
            resolved["cross_references_dir"] = xr_path
            del metadata_paths["cross_references"]
            resolved["metadata_paths"] = metadata_paths
        else:
            resolved["cross_references_dir"] = None
    else:
        resolved["cross_references_dir"] = None

    resolved["llm_sections"] = cfg.get("sections", [
        "executive-summary", "program-structure", "control-flow-analysis",
        "data-flow-analysis", "inter-program-communication", "business-logic",
        "error-handling", "technical-details", "code-references",
    ])
    resolved["skip_sections"] = set(cfg.get("skip_sections", [
        "document-header", "detailed-code-explanation", "metadata-appendix",
    ]))

    # Deterministic sections — generated from metadata by pure-Python functions.
    # Any section_id in this list will try deterministic generation first, falling
    # back to RLM if the required metadata is missing.
    resolved["deterministic_sections"] = cfg.get("deterministic_sections", [])

    # Optional λ-RLM-style hints: section_id -> plan name. Recognised plans:
    # "summarise" | "search" | "pairwise". The pipeline injects a one-line nudge
    # into the root prompt so the LLM starts with the right combinator chain.
    resolved["section_plans"] = cfg.get("section_plans", {}) or {}

    # Sections that should run via the λ-RLM-style planner (planner-driven,
    # no REPL loop, no LLM-authored control flow). Section IDs listed here
    # are dispatched to demo/rlm/planner.py:run_planner. Sections without
    # a listed entry fall through to the REPL pipeline.
    resolved["use_planner_for"] = cfg.get("use_planner_for") or []

    # Optional per-section pairwise activation. Maps section_id -> {a, b}
    # where each value is a dotted path into metadata. When present, the
    # planner uses CROSS(a_list, b_list) as items instead of page_index blocks.
    resolved["pairwise_sections"] = cfg.get("pairwise_sections") or {}

    return resolved


# =============================================================================
# SDK query helper — used for sub-LLM calls (one-shot via query())
# Root LLM calls use ClaudeSDKClient for multi-turn conversation.
# =============================================================================


async def call_claude(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
    max_thinking_tokens: int | None = None,
    max_output_tokens: int | None = None,
    max_retries: int = 5,
    base_delay: float = 2.0,
) -> tuple[str, dict | None]:
    """
    Call Claude via the Agent SDK query() function with retry logic.
    Used for sub-LLM calls from within REPL code (llm_query / llm_query_batched).

    Returns:
        (response_text, result_info_dict)
    """
    opts: dict = {
        "allowed_tools": [],
        "disallowed_tools": DISALLOWED_TOOLS,
    }
    if model:
        opts["model"] = model
    if system_prompt:
        opts["system_prompt"] = system_prompt
    if max_thinking_tokens is not None:
        opts["max_thinking_tokens"] = max_thinking_tokens
    if max_output_tokens is not None:
        opts["env"] = {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output_tokens)}

    options = ClaudeAgentOptions(**opts)

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response_text = ""
            result_info = None

            async for message in query(prompt=prompt, options=options):
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            response_text += block.text
                elif isinstance(message, ResultMessage):
                    result_info = {
                        "usage": message.usage,
                        "total_cost_usd": message.total_cost_usd,
                        "duration_ms": message.duration_ms,
                        "duration_api_ms": message.duration_api_ms,
                        "is_error": message.is_error,
                        "num_turns": message.num_turns,
                        "session_id": message.session_id,
                    }
                    if message.is_error:
                        raise RuntimeError(
                            f"Claude returned error: {message.result or response_text}"
                        )

            return response_text, result_info

        except Exception as e:
            error_str = str(e).lower()
            is_retryable = (
                "429" in str(e)
                or "rate" in error_str
                or "too many" in error_str
                or "500" in str(e)
                or "internal server error" in error_str
                or "overloaded" in error_str
            )

            if is_retryable and attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                print(f"    Retryable error, waiting {delay}s "
                      f"({attempt + 1}/{max_retries}): {str(e)[:200]}")
                await asyncio.sleep(delay)
                last_error = e
            else:
                raise

    if last_error:
        raise last_error
    return "", None


# =============================================================================
# PipelineREPL — sandboxed REPL environment (adapted from local_repl.py)
# =============================================================================


class PipelineREPL:
    """
    Sandboxed REPL environment for the RLM iteration loop.

    Provides llm_query(), llm_query_batched(), SHOW_VARS(), and FINAL_VAR()
    as callable functions inside the exec namespace. Sub-LLM calls go through
    claude_agent_sdk.query() via call_claude().

    Uses a dedicated background event loop for sub-LLM calls so they work
    safely from within synchronous exec() while the main event loop (used by
    ClaudeSDKClient for the root LLM) is running.
    """

    def __init__(self, llm_config: dict):
        """
        Args:
            llm_config: Dict with sub_model, max_output_tokens, max_thinking_tokens.
        """
        self.llm_config = llm_config
        self._lock = threading.Lock()
        self._sub_llm_calls = 0
        self._total_cost = 0.0
        self._pending_sub_calls: list[dict] = []

        # Concurrency limit for sub-LLM calls.
        # Each call_claude() spawns a Node.js CLI subprocess (~190MB RAM).
        # Without a limit, 15 concurrent calls can exhaust system memory and
        # trigger heavy swap I/O.  Cap at CPU count to avoid RAM pressure while
        # keeping all cores busy.
        self._max_concurrent = os.cpu_count() or 4

        # Background event loop for sub-LLM calls.
        # Required because exec() is synchronous but call_claude() is async.
        # We can't use asyncio.run() here since the main loop is already running
        # (ClaudeSDKClient uses it for root LLM conversation).
        self._sub_loop = asyncio.new_event_loop()
        self._sub_thread = threading.Thread(
            target=self._sub_loop.run_forever, daemon=True
        )
        self._sub_thread.start()

        # Sandboxed namespace
        self.globals: dict = {
            "__builtins__": _SAFE_BUILTINS.copy(),
            "__name__": "__main__",
        }
        self.locals: dict = {}

        # Inject helper functions
        self.globals["llm_query"] = self._llm_query
        self.globals["llm_query_batched"] = self._llm_query_batched
        self.globals["FINAL_VAR"] = self._final_var
        self.globals["SHOW_VARS"] = self._show_vars

        # Inject pre-verified combinator library (λ-RLM style).
        # MAP, FILTER, REDUCE_CONCAT, CROSS are deterministic, pre-tested
        # functions the root LLM can compose instead of writing ad-hoc loops.
        from rlm import register_in_repl

        register_in_repl(self.globals)

    def add_context(self, data, var_name: str = "context"):
        """Store data directly in the REPL locals namespace."""
        self.locals[var_name] = data

    def execute_code(self, code: str) -> dict:
        """
        Execute code in the persistent namespace with stdout/stderr capture.

        Clears the pending sub-call list before execution so that sub-LLM calls
        made during this code block are captured per-block (like LocalREPL._pending_llm_calls).

        Returns:
            {"stdout": str, "stderr": str, "sub_calls": list[dict], "execution_time": float}
        """
        self._pending_sub_calls = []

        with self._lock:
            old_stdout, old_stderr = sys.stdout, sys.stderr
            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            exec_start = time.time()
            try:
                sys.stdout, sys.stderr = stdout_buf, stderr_buf
                combined = {**self.globals, **self.locals}
                exec(code, combined, combined)

                # Update locals with new variables (skip globals and internals)
                for key, value in combined.items():
                    if key not in self.globals and not key.startswith("_"):
                        self.locals[key] = value

                stdout = stdout_buf.getvalue()
                stderr = stderr_buf.getvalue()
            except Exception as e:
                stdout = stdout_buf.getvalue()
                stderr = stderr_buf.getvalue() + f"\n{type(e).__name__}: {e}"
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr
                exec_elapsed = time.time() - exec_start

        return {
            "stdout": stdout,
            "stderr": stderr,
            "sub_calls": list(self._pending_sub_calls),
            "execution_time": exec_elapsed,
        }

    def _llm_query(self, prompt: str, model: str | None = None) -> str:
        """Query a sub-LLM via call_claude(). Dispatches to background event loop."""
        sub_model = model or self.llm_config["sub_model"]
        call_start = time.time()
        try:
            coro = call_claude(
                prompt=prompt,
                model=sub_model,
                max_thinking_tokens=self.llm_config.get("max_thinking_tokens"),
                max_output_tokens=self.llm_config.get("max_output_tokens"),
            )
            future = asyncio.run_coroutine_threadsafe(coro, self._sub_loop)
            response_text, result_info = future.result()
            call_elapsed = time.time() - call_start
            self._sub_llm_calls += 1
            cost = (result_info or {}).get("total_cost_usd") or 0
            self._total_cost += cost
            self._pending_sub_calls.append({
                "model": sub_model,
                "prompt": prompt,
                "prompt_length": len(prompt),
                "response": response_text,
                "response_length": len(response_text),
                "cost_usd": cost,
                "duration_s": round(call_elapsed, 2),
                "usage": (result_info or {}).get("usage"),
                "is_error": False,
            })
            return response_text
        except Exception as e:
            call_elapsed = time.time() - call_start
            self._pending_sub_calls.append({
                "model": sub_model,
                "prompt": prompt,
                "prompt_length": len(prompt),
                "response": str(e),
                "response_length": 0,
                "cost_usd": 0,
                "duration_s": round(call_elapsed, 2),
                "usage": None,
                "is_error": True,
            })
            return f"Error: LLM query failed - {e}"

    def _llm_query_batched(self, prompts: list[str], model: str | None = None) -> list[str]:
        """Query multiple sub-LLMs concurrently. Dispatches to background event loop."""
        sub_model = model or self.llm_config["sub_model"]

        sem = asyncio.Semaphore(self._max_concurrent)

        async def _throttled_call(prompt: str):
            async with sem:
                return await call_claude(
                    prompt=prompt,
                    model=sub_model,
                    max_thinking_tokens=self.llm_config.get("max_thinking_tokens"),
                    max_output_tokens=self.llm_config.get("max_output_tokens"),
                )

        async def _run_batch():
            tasks = [_throttled_call(p) for p in prompts]
            return await asyncio.gather(*tasks, return_exceptions=True)

        batch_start = time.time()
        try:
            future = asyncio.run_coroutine_threadsafe(_run_batch(), self._sub_loop)
            results = future.result()
            batch_elapsed = time.time() - batch_start
            per_call_time = batch_elapsed / max(len(results), 1)
            responses = []
            for i, r in enumerate(results):
                if isinstance(r, Exception):
                    self._pending_sub_calls.append({
                        "model": sub_model,
                        "prompt": prompts[i],
                        "prompt_length": len(prompts[i]),
                        "response": str(r),
                        "response_length": 0,
                        "cost_usd": 0,
                        "duration_s": round(per_call_time, 2),
                        "usage": None,
                        "is_error": True,
                    })
                    responses.append(f"Error: LLM query failed - {r}")
                else:
                    response_text, result_info = r
                    self._sub_llm_calls += 1
                    cost = (result_info or {}).get("total_cost_usd") or 0
                    self._total_cost += cost
                    duration_ms = (result_info or {}).get("duration_ms")
                    self._pending_sub_calls.append({
                        "model": sub_model,
                        "prompt": prompts[i],
                        "prompt_length": len(prompts[i]),
                        "response": response_text,
                        "response_length": len(response_text),
                        "cost_usd": cost,
                        "duration_s": round(duration_ms / 1000, 2) if duration_ms else round(per_call_time, 2),
                        "usage": (result_info or {}).get("usage"),
                        "is_error": False,
                    })
                    responses.append(response_text)
            return responses
        except Exception as e:
            batch_elapsed = time.time() - batch_start
            per_call_time = batch_elapsed / max(len(prompts), 1)
            for i, p in enumerate(prompts):
                self._pending_sub_calls.append({
                    "model": sub_model,
                    "prompt": p,
                    "prompt_length": len(p),
                    "response": str(e),
                    "response_length": 0,
                    "cost_usd": 0,
                    "duration_s": round(per_call_time, 2),
                    "usage": None,
                    "is_error": True,
                })
            return [f"Error: LLM query failed - {e}"] * len(prompts)

    def _final_var(self, variable_name: str) -> str:
        """Return the value of a variable as a final answer."""
        variable_name = variable_name.strip().strip("\"'")
        if variable_name in self.locals:
            return str(self.locals[variable_name])
        available = [k for k in self.locals.keys() if not k.startswith("_")]
        if available:
            return (
                f"Error: Variable '{variable_name}' not found. "
                f"Available variables: {available}. "
                f"You must create and assign a variable BEFORE calling FINAL_VAR on it."
            )
        return (
            f"Error: Variable '{variable_name}' not found. "
            f"No variables have been created yet. "
            f"You must create and assign a variable in a REPL block BEFORE calling FINAL_VAR on it."
        )

    def _show_vars(self) -> str:
        """Show all available variables in the REPL environment."""
        available = {k: type(v).__name__ for k, v in self.locals.items() if not k.startswith("_")}
        if not available:
            return "No variables created yet. Use ```repl``` blocks to create variables."
        return f"Available variables: {available}"

    def get_stats(self) -> dict:
        """Return stats about sub-LLM usage."""
        return {
            "sub_llm_calls": self._sub_llm_calls,
            "sub_llm_cost_usd": self._total_cost,
        }

    def cleanup(self):
        """Shut down the background event loop used for sub-LLM calls."""
        self._sub_loop.call_soon_threadsafe(self._sub_loop.stop)
        self._sub_thread.join(timeout=5)


# =============================================================================
# Parsing functions (adapted from rlm/utils/parsing.py)
# =============================================================================


def calibrate_token_ratio(sample_text: str, model: str) -> float:
    """Measure actual chars-per-token ratio using Anthropic's count_tokens endpoint (free, no inference)."""
    try:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.count_tokens(
            model=model,
            messages=[{"role": "user", "content": sample_text}],
        )
        ratio = len(sample_text) / resp.input_tokens
        return ratio
    except Exception:
        return 3.5  # Anthropic's recommended fallback


def find_code_blocks(text: str) -> list[str]:
    """Find ```repl``` code blocks in text and return list of code contents."""
    pattern = r"```repl\s*\n(.*?)\n```"
    results = []
    for match in re.finditer(pattern, text, re.DOTALL):
        code_content = match.group(1).strip()
        results.append(code_content)
    return results


def find_final_answer(text: str, repl: "PipelineREPL | None" = None) -> str | None:
    """
    Find FINAL(...) or FINAL_VAR(...) in response text.

    If FINAL_VAR is found and a repl is provided, retrieves the variable value.
    Returns None if no final answer pattern is found.
    """
    # Check for FINAL_VAR pattern first - must be at start of line
    final_var_pattern = r"^\s*FINAL_VAR\((.*?)\)"
    match = re.search(final_var_pattern, text, re.MULTILINE | re.DOTALL)
    if match:
        variable_name = match.group(1).strip().strip('"').strip("'")
        if repl is not None:
            result = repl.execute_code(f"print(FINAL_VAR({variable_name!r}))")
            final_answer = result["stdout"].strip()
            if final_answer == "":
                final_answer = result["stderr"].strip() or ""
            return final_answer
        return None

    # Check for FINAL pattern - must be at start of line
    final_pattern = r"^\s*FINAL\((.*)\)\s*$"
    match = re.search(final_pattern, text, re.MULTILINE | re.DOTALL)
    if match:
        return match.group(1).strip()

    return None


def format_execution_result(result: dict) -> str:
    """Format an execution result dict (stdout + stderr) as a string."""
    parts = []
    if result["stdout"]:
        parts.append(result["stdout"])
    if result["stderr"]:
        parts.append(result["stderr"])
    return "\n".join(parts) if parts else "No output"


# =============================================================================
# System prompt — adapted from RLM's prompt for COBOL documentation
# =============================================================================

PIPELINE_SYSTEM_PROMPT = textwrap.dedent("""\
You are tasked with generating a section of COBOL program documentation. You have access to a REPL environment with the program's detailed code explanation and metadata, and you can query sub-LLMs to help analyze and synthesize the content.

## A. REPL Variables & Functions

The REPL environment is initialized with:
1. `context` (string) — the full detailed code-block explanation for the program.
2. `metadata` (dict) — structured analysis from static-analysis tools (keys vary per run; may include superbol_cfg, ctags, syntax_tree, structural_outline, treesitter_graph, chunking_boundaries, or others). Use `metadata.keys()` to discover what is available.
3. `section_instruction` (string) — the template instruction for the section you must generate.
4. `section_title` (string) — the section's display title.
5. `program_name` (string) — the COBOL program identifier.
6. `llm_query(prompt, model=None)` — query a sub-LLM. See context metadata below for exact capacity per call.
7. `llm_query_batched(prompts, model=None)` — concurrent sub-LLM queries. Much faster than sequential llm_query calls for independent queries. Returns results in the same order as input prompts.
8. `SHOW_VARS()` — returns all variables you have created.
9. `print()` — view output and continue reasoning.

### A1. Pre-Verified Combinator Library (PREFER THESE OVER MANUAL LOOPS)

Four trusted, deterministic functions are pre-loaded in your REPL. They are
already tested and CANNOT raise unexpected errors when given the right input
shapes. **Do NOT redefine them. Compose them.**

- `MAP(fn, items)` → `[fn(x) for x in items]`. Use to fan a function (often
  `llm_query`) across a list of blocks/chunks. For independent llm_query calls,
  prefer `llm_query_batched` — `MAP(llm_query, ...)` is sequential.
- `FILTER(predicate, items)` → keep `x` where `predicate(x)` is truthy. Use for
  retrieval (Stage 1/2) and relevance gating.
- `REDUCE_CONCAT(items, sep="\\n\\n")` → join a list of strings into one. Use as
  the final aggregation before `FINAL(...)`.
- `CROSS(a, b)` → all `(a_i, b_j)` pairs. Use for pairwise sections like
  inter-program-communication.

**Why use them:** the root LLM's job is to *compose* these, not to re-author
loops every iteration. Combinator chains are shorter, more auditable, and
keep iteration counts predictable.

**Recommended chains by section type:**

```repl
# Summarise / Narrative (executive-summary, business-logic, program-structure)
relevant = FILTER(lambda b: any(t in b.get('tags', []) for t in topic_terms), blocks)
parts = llm_query_batched([f"Summarise: {b['text']}" for b in relevant])
FINAL(REDUCE_CONCAT(parts))

# Search / Targeted extraction (error-handling)
hits = FILTER(lambda b: 'error' in (b.get('purpose') or '').lower(), blocks)
findings = llm_query_batched([f"Extract error path: {b['text']}" for b in hits])
FINAL(REDUCE_CONCAT(findings))

# Pairwise (inter-program-communication)
pairs = CROSS(callers, callees)
edges = llm_query_batched([f"Describe relationship: {a} -> {b}" for a, b in pairs])
FINAL(REDUCE_CONCAT(edges))
```

The combinators are AVAILABLE — write `print(MAP)` if you want to confirm.

When you want to execute Python code, wrap it in triple backticks with 'repl' language identifier:
```repl
print("hello")
```

**HOW THE REPL WORKS (CRITICAL — READ CAREFULLY):**

- The ```repl``` blocks you write are **actually executed** by the pipeline between iterations.
  You are NOT describing a plan — you are writing code that WILL run.
- After you submit a response containing ```repl``` blocks, the pipeline:
  1. Extracts every ```repl``` block from your message (in order).
  2. Executes each one in a persistent Python REPL (variables carry over between blocks).
  3. Feeds all stdout output back to you in the next iteration.
- You will then see the actual print() output and can continue based on real data.
- You can write MULTIPLE ```repl``` blocks in a single response — they all execute.

**DO NOT:**
- Say "the REPL environment must be executed" — it IS executed automatically, every turn.
- Say "I cannot execute REPL blocks" or "the repl skill is not available" — this is wrong.
  The ```repl``` fenced code blocks are the execution mechanism.
- Call FINAL() with placeholder text like "[To be populated by REPL execution]" — that means
  you skipped the REPL and gave up. Run the REPL, read the output, then FINAL() with real content.
- Treat this like Claude Code "plan mode" — this is a different environment.

**DO:**
- Write ```repl``` blocks in iteration 1 to explore metadata and print what you find.
- Read the stdout that comes back in iteration 2.
- Write more ```repl``` blocks based on what you saw, calling llm_query_batched() where needed.
- Only call FINAL() once you have concrete, verified content assembled from real REPL output.

## B. Document Structure

Your `context` is a markdown string with a consistent hierarchy:
- `## Hash-ID: ... | Chunk N/M | Lines: X-Y` — top-level chunks (one per code region)
  - `### COBOL Code (Complete Verbatim Copy)` — raw source lines
  - `### Explanation by Block` — detailed analysis
    - `#### Block N: TITLE (Lines X-Y)` — individual block explanations
  - `### Chunk Completion Checklist` — verification checklist

The document size varies but this structure is always the same.

## C. Split Context Into Chunks

Your FIRST ```repl``` block MUST prepare your context for analysis. Choose the appropriate
strategy based on whether a `page_index` tree is available in `metadata`:

### C1. With PageIndex tree (preferred when available)

If `metadata` contains a `page_index` key, use it for targeted retrieval instead of
brute-force splitting. The tree has a **chunk → block** hierarchy. Each chunk may have
`tags` (keyword list) and `retrieval_questions` (questions the chunk can answer).
Each block has `summary`, `purpose`, `technical_details`, `cross_references`,
`call_flow`, and `data_flow` fields.

**Three-stage retrieval:**
1. **Stage 1 — Chunk selection via tags + questions**: Scan chunk `tags` and
   `retrieval_questions` to find chunks relevant to THIS section's topic.
   This is fast keyword/semantic matching — no need to read block details yet.
   **Fallback**: If no chunks match, scan all chunks by `summary` instead.
2. **Stage 2 — Block selection via summaries**: Within relevant chunks, scan
   block `summary` and `purpose` fields to identify specific blocks.
3. **Stage 3 — Assemble enriched context and send**: For each selected block,
   combine ALL its structured fields (`purpose`, `technical_details`,
   `cross_references`, `call_flow`, `data_flow`) AND its full `text` into one
   enriched prompt. Send this combined context to sub-LLMs via llm_query_batched.
   The sub-LLM receives pre-digested metadata alongside raw text, so it doesn't
   have to parse text to find call flows or dependencies — they're already extracted.

```repl
pi = metadata.get('page_index', {})
tree = pi.get('structure', [])
if tree:
    print(f"PageIndex tree: {len(tree)} chunks")
    # Stage 1: Find relevant chunks by tags and retrieval questions
    section_topic = section_title.lower()
    relevant_chunks = []
    for chunk in tree:
        tags = [t.lower() for t in chunk.get('tags', [])]
        questions = [q.lower() for q in chunk.get('retrieval_questions', [])]
        summary = chunk.get('summary', '').lower()
        # Check if any tag, question, or summary relates to this section
        if any(topic_word in ' '.join(tags + questions + [summary])
               for topic_word in section_topic.split()):
            relevant_chunks.append(chunk)
            print(f"  MATCH [{chunk['node_id']}] {chunk['title']}")
            print(f"    tags: {chunk.get('tags', [])[:5]}...")
        else:
            print(f"  skip  [{chunk['node_id']}] {chunk['title']}")
    print(f"Selected {len(relevant_chunks)}/{len(tree)} chunks")
```

### C2. Without PageIndex (fallback)

If no `page_index` is available, split `context` on `## Hash-ID` boundaries:
1. Split using `import re; chunks = [c for c in re.split(r'(?=^## Hash-ID:)', context, flags=re.MULTILINE) if c.strip()]`
2. Print the number of chunks and each chunk's size to decide your chunking strategy

Do NOT call llm_query or llm_query_batched until you have reviewed the available chunks or tree.

## D. Chunking Strategy (Decision Tree)

### D1. With PageIndex tree (three-stage retrieval)

1. **Stage 1 — Chunk selection via tags/questions**: Match chunk `tags` and `retrieval_questions`
   against this section's topic keywords. Select chunks where tags/questions overlap with the topic.
   When in doubt, include the chunk — it's cheaper to send extra blocks than to miss relevant ones.
   **Fallback**: If NO chunks match via tags/questions, skip Stage 1 and fall back to scanning
   all chunks using `title`, `summary`, and block `summary`/`purpose` fields (i.e., go directly
   to Stage 2 across all chunks).
2. **Stage 2 — Block selection via summaries**: Within selected chunks (or all chunks if Stage 1
   had no matches), scan block `summary` and `purpose` fields to identify blocks relevant
   to this section.
3. **Stage 3 — Assemble enriched context and send**: For each selected block, **assemble a
   combined context** from ALL its structured fields (`purpose`, `technical_details`,
   `cross_references`, `call_flow`, `data_flow`) AND its full `text`. Send this enriched
   context to sub-LLMs via llm_query_batched. The sub-LLM receives pre-digested metadata
   alongside raw text, so it doesn't have to parse the text to find call flows or
   dependencies — they're already extracted at the top.

**Direct computation alternative**: For sections that only need facts (counts, lists of
dependencies, etc.), you may compute directly from structured fields without calling
sub-LLMs at all. For example, iterate `block['cross_references']['dependencies']` to
collect all external dependencies. Reserve sub-LLM calls for prose synthesis.

### D2. Without PageIndex (fallback)

Based on the context metadata provided below, follow this decision tree:
- If total context fits in 1-2 sub-LLM calls → send chunks directly (concatenate adjacent chunks as needed)
- If context is larger → one call per chunk from the `chunks` list via llm_query_batched
- If individual chunks exceed sub-LLM capacity → split further on `#### Block` boundaries within that chunk

CRITICAL: Every chunk MUST be sent to at least one sub-LLM call. Do not skip chunks.
Prefer `llm_query_batched()` over sequential `llm_query()` calls whenever you have multiple independent prompts.

## D3. Metadata-Driven Sections

Some sections rely primarily on structured `metadata` rather than the prose `context`.
Read `section_instruction` carefully:
- If it says to use metadata, work DIRECTLY with the `metadata` dict in your ```repl``` blocks.
- You may still use `context` chunks for supplementary detail, but metadata is the primary source.
- For metrics and counts, compute them yourself in ```repl``` code rather than asking sub-LLMs to count.

**IMPORTANT — Discovering available metadata:**
The `metadata` dict contains only the sources configured for this run. ALWAYS start by
inspecting what is available before assuming a specific key exists:

```repl
print("Available metadata keys:", list(metadata.keys()))
for key, val in metadata.items():
    if isinstance(val, dict):
        print(f"  {key}: dict with keys {list(val.keys())[:10]}")
    elif isinstance(val, list):
        print(f"  {key}: list with {len(val)} entries")
    else:
        print(f"  {key}: {type(val).__name__}")
```

### Known metadata formats and how to use them

Below are the metadata formats the pipeline supports. Not all will be present in every run —
use only the keys that `metadata.keys()` reports.

**superbol_cfg** — SuperBol control-flow graph (COBOL programs):
  Top-level keys: `_metadata`, `statistics`, `nodes`, `performs`, `gotos`, `external_calls`, `dynamic_calls`.
  ```repl
  cfg = metadata.get('superbol_cfg', {})
  nodes = cfg.get('nodes', [])         # list of {name, raw_label, type, line}
  performs = cfg.get('performs', {})    # {caller: {callee: [line_numbers]}}
  gotos = cfg.get('gotos', {})         # {caller: {target: [line_numbers]}}
  ext_calls = cfg.get('external_calls', [])  # [{from, to, line}]
  print(f"CFG: {len(nodes)} nodes, {len(performs)} perform relationships")
  ```

**ctags** — CTags symbol index:
  Top-level keys: `success`, `tags_file`, `tag_count`, `command`, `format`, and optionally parsed tag entries.
  ```repl
  ctags = metadata.get('ctags', {})
  print(f"Tags: {ctags.get('tag_count', 0)} symbols")
  ```

**syntax_tree** — Tree-sitter full AST:
  Top-level keys: `success`, `language`, `ast`, `node_count`.
  `ast` is a recursive tree of `{type, is_named, start_byte, end_byte, start_point, end_point, text, children}`.
  ```repl
  st = metadata.get('syntax_tree', {})
  ast = st.get('ast', {})
  print(f"Language: {st.get('language')}, root type: {ast.get('type')}, nodes: {st.get('node_count')}")
  # Walk top-level children
  for child in ast.get('children', []):
      print(f"  {child['type']} (lines {child['start_point']['row']}-{child['end_point']['row']})")
  ```

**structural_outline** — High-level code outline (classes, methods, fields):
  Top-level keys: `success`, `outline`. `outline` contains `file`, `classes` (list of {name, line, kind, pattern, methods, fields}).
  ```repl
  so = metadata.get('structural_outline', {})
  outline = so.get('outline', {})
  classes = outline.get('classes', [])
  print(f"Classes: {len(classes)}")
  for cls in classes:
      methods = cls.get('methods', [])
      print(f"  {cls['name']} (line {cls['line']}): {len(methods)} methods")
  ```

**treesitter_graph** — Tree-sitter scope/symbol graph:
  A list of graph nodes, each with `id`, `edges`, `attrs` (containing `name`, `type`, `start_row`, `end_row`).
  ```repl
  graph = metadata.get('treesitter_graph', [])
  if isinstance(graph, dict):
      graph = graph.get('graph', graph.get('nodes', []))
  print(f"Graph: {len(graph)} nodes")
  # Group by type
  from collections import Counter
  types = Counter(n.get('attrs', {}).get('type', {}).get('string', 'unknown') for n in graph)
  for t, count in types.most_common(10):
      print(f"  {t}: {count}")
  ```

**chunking_boundaries** — Semantic chunking boundaries:
  Top-level keys: `success`, `file_path`, `file_size`, `graph_nodes`, `graph`, `command`.
  `graph` is a list of scope nodes similar to `treesitter_graph`.
  ```repl
  cb = metadata.get('chunking_boundaries', {})
  graph = cb.get('graph', [])
  print(f"Chunking graph: {len(graph)} boundary nodes, file size: {cb.get('file_size', 'N/A')}")
  ```

**page_index** — PageIndex hierarchical document tree (generated from code explanation markdown):
  Top-level keys: `doc_name`, `structure`, optionally `doc_description`.
  `structure` is a recursive tree of `{title, node_id, summary/prefix_summary, text, line_num, nodes[]}`.
  Leaf nodes have `summary`, parent nodes have `prefix_summary`. `text` contains the full section content.
  This is the PRIMARY tool for targeted retrieval — see Section C1 and D1 above.
  ```repl
  pi = metadata.get('page_index', {})
  tree = pi.get('structure', [])
  print(f"PageIndex: {pi.get('doc_name')}, {len(tree)} top-level sections")

  # Flatten tree to find relevant sections by summary
  def flatten(nodes, depth=0):
      result = []
      for n in nodes:
          result.append((depth, n))
          result.extend(flatten(n.get('nodes', []), depth+1))
      return result

  for depth, node in flatten(tree):
      summary = node.get('summary', node.get('prefix_summary', ''))[:100]
      has_text = 'yes' if node.get('text') else 'no'
      print(f"{'  '*depth}[{node.get('node_id')}] {node['title']} (text={has_text}) | {summary}")
  ```

**cross_references** — LSP-derived call/dependency edges for the current file (verified, deterministic):
  Top-level keys: `file`, `symbols`, `cross_file_outgoing`, `cross_file_incoming`, `intra_file_refs`.
  - `symbols`: per-file inventory `[{name, kind_name, parent, line, range_start, range_end}, ...]`
  - `cross_file_outgoing`: symbols defined in THIS file, referenced in OTHER files
    `[{symbol, kind, defined_in, defined_at_line, referenced_in, referenced_at_line}, ...]`
  - `cross_file_incoming`: symbols defined in OTHER files, referenced in THIS file (i.e., this file's
    external dependencies) — same shape as `cross_file_outgoing`.
  - `intra_file_refs`: references WITHIN this file, resolved with from→to relationship
    `[{file, from_symbol, from_kind, from_line, to_symbol, to_kind, to_line, relationship}, ...]`

  Use this PRIMARY for graph/table sections (Assembly References, Control Flow, Code References,
  dependency Mermaid diagrams). The data is verified by the language server — no LLM inference
  needed. Compute counts, build Mermaid edges, and generate tables directly in REPL Python code.
  Reserve sub-LLM calls for prose synthesis only (e.g., business context narrative).

  ```repl
  xr = metadata.get('cross_references', {})
  print(f"File: {xr.get('file')}")
  print(f"  Symbols: {len(xr.get('symbols', []))}")
  print(f"  Outgoing (this file used by others): {len(xr.get('cross_file_outgoing', []))}")
  print(f"  Incoming (this file uses externals): {len(xr.get('cross_file_incoming', []))}")
  print(f"  Intra-file refs: {len(xr.get('intra_file_refs', []))}")
  ```

For **any other metadata key** you encounter, start by inspecting its structure:
```repl
import json
unknown = metadata.get('some_key', {})
print(json.dumps(unknown, indent=2)[:2000])  # preview first 2000 chars
```

## E. Grounding Rules (STRICT)

1. Every paragraph name, variable name, line number, and numeric value you include in the final output MUST appear verbatim in either `context` or `metadata`. If you cannot find a specific name or number in the source data, do NOT invent one. Write "Not identified in source" or omit the detail entirely.
2. Do NOT expand acronyms unless the expansion appears explicitly in the source data. If an acronym (e.g., TDAR, TDAS) appears without expansion in the context, use it as-is without guessing what it stands for.
3. When the section template asks for information you cannot find in the source data, say so explicitly rather than filling in plausible-sounding content. A shorter, accurate section is always better than a longer, fabricated one.
4. Line number ranges must have the start line ≤ end line. If you are unsure of an exact line number, omit it rather than guessing.
5. Before calling FINAL/FINAL_VAR, verify your output in a ```repl``` block: check that key paragraph names and line numbers you cite actually exist in `context` or `metadata`.

## F. Scope Discipline

Each section is generated independently. To avoid redundancy in the final document:
- Include a fact only if it is directly relevant to THIS section's topic.
- Do not repeat background context (e.g., program overview, platform details) that belongs in the Executive Summary.
- Prefer referencing other sections ("see Control Flow Analysis") over restating their content.

## G. Worked Examples

Example 1a — With PageIndex tree (preferred, mandatory first step when page_index is available):
```repl
pi = metadata.get('page_index', {})
tree = pi.get('structure', [])
if tree:
    print(f"PageIndex tree available: {len(tree)} top-level sections")
    def flatten(nodes, depth=0):
        result = []
        for n in nodes:
            result.append((depth, n))
            result.extend(flatten(n.get('nodes', []), depth+1))
        return result
    all_nodes = flatten(tree)
    print(f"Total nodes: {len(all_nodes)}")
    for depth, node in all_nodes:
        summary = node.get('summary', node.get('prefix_summary', ''))[:80]
        print(f"{'  '*depth}[{node.get('node_id')}] {node['title'][:50]} | {summary}")
else:
    print("No PageIndex tree — falling back to Hash-ID splitting")
```

Example 1b — Without PageIndex (fallback, split context on Hash-ID boundaries):
```repl
import re
chunks = [c for c in re.split(r'(?=^## Hash-ID:)', context, flags=re.MULTILINE) if c.strip()]
print(f"Total: {len(context):,} chars, {len(chunks)} chunks")
for i, chunk in enumerate(chunks):
    header = chunk.split('\\n')[0][:80]
    print(f"  Chunk {i+1}: {len(chunk):,} chars | {header}")
```

Example 2a — Three-stage retrieval with PageIndex (tags → summaries → text):
```repl
# Stage 1: Select chunks by tags and retrieval questions
topic_words = set(section_title.lower().split())
relevant_chunks = []
for chunk in tree:
    tags = set(t.lower() for t in chunk.get('tags', []))
    questions = ' '.join(chunk.get('retrieval_questions', [])).lower()
    summary = chunk.get('summary', '').lower()
    searchable = tags | set(summary.split()) | set(questions.split())
    if topic_words & searchable:
        relevant_chunks.append(chunk)
print(f"Stage 1: {len(relevant_chunks)}/{len(tree)} chunks matched by tags/questions")

# Fallback: if no chunks matched by tags/questions, scan all chunks by summary
if not relevant_chunks:
    print("  No tag/question matches — falling back to summary-based scan of all chunks")
    relevant_chunks = tree

# Stage 2: Select blocks by summary and structured fields
relevant_blocks = []
for chunk in relevant_chunks:
    for block in chunk.get('nodes', []):
        summary = block.get('summary', '').lower()
        purpose = str(block.get('purpose', {})).lower()
        if any(w in summary or w in purpose for w in topic_words):
            relevant_blocks.append(block)
print(f"Stage 2: {len(relevant_blocks)} blocks matched by summary/purpose")

# Stage 3: Assemble enriched context per block (structured fields + text)
def assemble_block_context(block):
    parts = [f"Block: {block['title']}"]
    if block.get('summary'):
        parts.append(f"\nSummary: {block['summary']}")
    if block.get('purpose'):
        parts.append("\nPurpose:")
        for k, v in block['purpose'].items():
            parts.append(f"  {k.replace('_', ' ').title()}: {v}")
    if block.get('technical_details'):
        parts.append("\nTechnical Details:")
        for k, v in block['technical_details'].items():
            parts.append(f"  {k.replace('_', ' ').title()}: {v}")
    if block.get('cross_references'):
        parts.append("\nCross-References:")
        for k, v in block['cross_references'].items():
            parts.append(f"  {k.replace('_', ' ').title()}: {v}")
    if block.get('call_flow'):
        parts.append("\nCall Flow:")
        for entry in block['call_flow']:
            parts.append(f"  {entry}")
    if block.get('data_flow'):
        parts.append("\nData Flow:")
        for entry in block['data_flow']:
            parts.append(f"  {entry}")
    if block.get('text'):
        parts.append(f"\n--- Full Text ---\n{block['text']}")
    return "\n".join(parts)

query = (
    f"Extract information relevant to '{section_title}' from this code block. "
    f"You receive both pre-extracted structured fields (Purpose, Technical Details, "
    f"Cross-References, Call Flow, Data Flow) and the full text. Use the structured "
    f"fields as primary facts and the text for nuance. "
    f"Return ONLY facts explicitly stated. Do NOT infer or invent names, values, or line numbers. "
    f"No reasoning, no meta-commentary, no preambles. Start directly with the findings."
)
prompts = [f"{query}\n\n{assemble_block_context(b)}" for b in relevant_blocks]
results = llm_query_batched(prompts)
for i, r in enumerate(results):
    print(f"Block {relevant_blocks[i]['node_id']} findings: {r[:200]}...")
```

Example 2b — Batch extraction per chunk without PageIndex (fallback):
```repl
query = (
    f"Extract information relevant to '{section_title}' from this code explanation. "
    f"Focus on the aspects described in the section instruction. "
    f"Return ONLY facts explicitly stated in the provided text. "
    f"Do NOT infer, extrapolate, or invent names, values, or line numbers "
    f"that are not literally present in the text. "
    f"Do NOT expand acronyms unless the expansion appears in the text. "
    f"If the text does not contain relevant information, return "
    f"'No relevant information found in this chunk.' "
    f"No reasoning, no meta-commentary, no preambles. Start directly with the findings."
)
prompts = [f"{query}\n\nChunk ({len(chunk):,} chars):\n{chunk}" for chunk in chunks]
results = llm_query_batched(prompts)
for i, r in enumerate(results):
    print(f"Chunk {i+1} findings: {r[:200]}...")
```

Example 3 — Buffer aggregation + synthesis (two-stage pattern):
```repl
combined = "\n\n".join(f"=== Chunk {i+1} ===\n{r}" for i, r in enumerate(results))
final_section = llm_query(
    f"Synthesize these extracted findings into the '{section_title}' documentation section. "
    f"Follow this template precisely:\n{section_instruction}\n\n"
    f"IMPORTANT: Only include facts that appear in the extracted findings below. "
    f"Do not add paragraph names, variable names, line numbers, or acronym expansions "
    f"that are not explicitly present in the findings. "
    f"If a template sub-section cannot be filled from the available findings, "
    f"write 'Information not available in source analysis' for that sub-section.\n\n"
    f"For any markdown tables, ensure they include a header row and separator row "
    f"(e.g., `| Col1 | Col2 |\\n|------|------|\\n| val | val |`). "
    f"Tables without headers are invalid markdown.\n\n"
    f"Return ONLY the final markdown content. Do not include reasoning, meta-commentary, "
    f"preambles, or explanations of your approach. Start directly with the section content.\n\n"
    f"Extracted findings:\n{combined}"
)
print(final_section[:500])
```

Example 4 — Verify before submitting (recommended final step):
```repl
import re
# Extract all UPPER-CASE-WITH-HYPHENS names from the output (paragraph/variable names)
names_in_output = set(re.findall(r'\b([A-Z][A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?)\b', final_section))
# Filter to names that look like COBOL identifiers (at least 4 chars, contain a hyphen)
cobol_names = {n for n in names_in_output if len(n) >= 4 and '-' in n}
# Check against source data
metadata_str = str(metadata) if metadata else ""
missing = sorted(n for n in cobol_names if n not in context and n not in metadata_str)
if missing:
    print(f"WARNING: {len(missing)} names not found in source: {missing[:20]}")
    print("Review and remove these from final_section before submitting.")
else:
    print(f"All {len(cobol_names)} COBOL names verified in source data.")
```

Example 5 — Using structured block fields directly (no sub-LLM needed):
```repl
# For sections about dependencies, calls, or cross-references, extract
# structured data directly from block fields instead of sending to sub-LLMs.

pi = metadata.get('page_index', {})
tree = pi.get('structure', [])

# Example: Collect all external dependencies across all blocks
all_deps = []
all_calls = []
for chunk in tree:
    for block in chunk.get('nodes', []):
        xrefs = block.get('cross_references', {})
        if xrefs.get('dependencies'):
            all_deps.append(f"{block['title']}: {xrefs['dependencies']}")
        tech = block.get('technical_details', {})
        if tech.get('calls') and tech['calls'] != 'None':
            all_calls.append(f"{block['title']}: {tech['calls']}")

print(f"Dependencies found in {len(all_deps)} blocks")
print(f"Call relationships found in {len(all_calls)} blocks")

# Example: Collect all call flows for control-flow sections
for chunk in tree:
    for block in chunk.get('nodes', []):
        if block.get('call_flow'):
            print(f"  {block['title']}:")
            for flow in block['call_flow']:
                print(f"    {flow}")
```

Example 6 — Discover all metadata sources:
```repl
print("Available metadata:", list(metadata.keys()))
for key in metadata:
    val = metadata[key]
    if isinstance(val, dict):
        print(f"  {key}: dict with keys {list(val.keys())[:8]}")
    elif isinstance(val, list):
        print(f"  {key}: list with {len(val)} entries")
```

## G2. Graph-heavy sections — use cross_references when available

For sections about dependencies, control flow, or code references, prefer
`metadata['cross_references']` over sub-LLM extraction. The data is verified by the
language server (LSP) — it is NOT inferred from prose. Build Mermaid diagrams and
tables in REPL Python code, and emit the section directly via FINAL() with minimal
or zero sub-LLM calls.

Example 7 — Build dependency Mermaid diagram from cross_references (Assembly References section):
```repl
xr = metadata.get('cross_references', {})
incoming = xr.get('cross_file_incoming', [])  # external symbols this file uses
outgoing = xr.get('cross_file_outgoing', [])  # this file's symbols used elsewhere

# Group incoming dependencies by source file
from collections import defaultdict
deps_by_file = defaultdict(list)
for ref in incoming:
    deps_by_file[ref['defined_in']].append(ref['symbol'])

# Build Mermaid graph: this file -> each external file it depends on
mermaid_lines = ["graph LR", f"  CURRENT[\"{program_name}\"]"]
for i, (src_file, symbols) in enumerate(sorted(deps_by_file.items())):
    node_id = f"DEP{i}"
    label = src_file.replace('"', '')
    mermaid_lines.append(f'  {node_id}["{label}<br/>({len(symbols)} symbols)"]')
    mermaid_lines.append(f'  CURRENT --> {node_id}')

mermaid = "```mermaid\n" + "\n".join(mermaid_lines) + "\n```"
print(mermaid[:500])
print(f"\nTotal dependencies: {len(deps_by_file)} files, {len(incoming)} symbol references")
```

Example 8 — Build call graph from intra_file_refs (Control Flow section):
```repl
xr = metadata.get('cross_references', {})
intra = xr.get('intra_file_refs', [])

# Build call graph edges (from_symbol -> to_symbol)
edges = set()
for ref in intra:
    edges.add((ref['from_symbol'], ref['to_symbol']))

mermaid_lines = ["graph LR"]
for src, dst in sorted(edges):
    # Sanitize node IDs for Mermaid (alphanumeric + underscore only)
    src_id = src.replace('.', '_').replace('-', '_')
    dst_id = dst.replace('.', '_').replace('-', '_')
    mermaid_lines.append(f'  {src_id}["{src}"] --> {dst_id}["{dst}"]')

mermaid = "```mermaid\n" + "\n".join(mermaid_lines) + "\n```"
print(f"Call graph: {len(edges)} edges from {len(intra)} references")
print(mermaid[:500])
```

Example 9 — Build symbols reference table (Code References section):
```repl
xr = metadata.get('cross_references', {})
symbols = xr.get('symbols', [])

# Group by kind
from collections import defaultdict
by_kind = defaultdict(list)
for s in symbols:
    by_kind[s['kind_name']].append(s)

# Build markdown table
lines = ["| Kind | Name | Parent | Line | Range |", "|---|---|---|---|---|"]
for kind, items in sorted(by_kind.items()):
    for s in sorted(items, key=lambda x: x['line']):
        lines.append(f"| {kind} | {s['name']} | {s.get('parent', '-')} | {s['line']} | {s['range_start']}-{s['range_end']} |")

table = "\n".join(lines)
print(f"Symbols table: {len(symbols)} entries across {len(by_kind)} kinds")
print(table[:500])
```

Example 10 — Compute exact dependency counts and incoming impact:
```repl
xr = metadata.get('cross_references', {})
outgoing = xr.get('cross_file_outgoing', [])

# Which symbols defined here are most depended on?
from collections import Counter
symbol_usage = Counter(ref['symbol'] for ref in outgoing)
files_depending_on_us = set(ref['referenced_in'] for ref in outgoing)

print(f"Files depending on this one: {len(files_depending_on_us)}")
print(f"Top 10 most-referenced symbols (blast radius):")
for sym, count in symbol_usage.most_common(10):
    print(f"  {sym}: referenced {count} times")
```

When using cross_references for graph-heavy sections, you can typically emit the section
with **zero or one** sub-LLM call (just to add narrative prose around the deterministic
table/diagram you computed in REPL). Do NOT ask sub-LLMs to extract dependencies from
prose when cross_references is available — the LSP data is the source of truth.

## H. Output & Final Answer

IMPORTANT: When you have completed generating the section content, you MUST provide a final answer:
1. Use FINAL(your final markdown content here) to provide the answer directly
2. Use FINAL_VAR(variable_name) to return a variable you created in the REPL as your final output

WARNING - COMMON MISTAKE: FINAL_VAR retrieves an EXISTING variable. You MUST create and assign the variable in a ```repl``` block FIRST, then call FINAL_VAR in a SEPARATE step.

CRITICAL: The variable name passed to FINAL_VAR must match EXACTLY a variable you created in
the REPL. Before calling FINAL_VAR, verify the variable exists by running `SHOW_VARS()` or
`print(type(YOUR_VAR))` in a ```repl``` block. If you have variables like `final_section`,
`narrative`, or `operations_catalog`, you must call `FINAL_VAR(final_section)` — NOT
`FINAL_VAR(final_output)` unless you actually created a variable named `final_output`.

SAFER ALTERNATIVE: When in doubt, use FINAL(content_string) directly — paste the markdown
content inline between the parentheses. This avoids variable-name mismatches entirely.

Output requirements:
- Output clean markdown suitable for direct inclusion in the final document.
- The pipeline adds `# {section_title}` automatically. Do NOT output any heading that repeats the section title (neither `# Section Title` nor `## Section Title`). Start directly with content or a sub-heading that is NOT the section title.
- Follow the section instruction's template and structure precisely.
- Every name, line number, and value in your output must be traceable to `context` or `metadata`. If you cannot verify a detail, omit it.

Think step by step, plan your approach, and execute immediately — do not just describe what you will do. Use the REPL and sub-LLMs extensively.
""")


def build_system_prompt(
    base_prompt: str,
    context_length: int,
    sub_llm_max_chars: int,
    chars_per_token: float,
) -> str:
    """Build system prompt with dynamic context metadata (mirrors rlm/utils/prompts.py)."""
    metadata = (
        f"\nContext metadata: Your primary context has {context_length:,} total characters "
        f"({context_length / chars_per_token:,.0f} estimated tokens) "
        f"split on `## Hash-ID` headers. Each sub-LLM call can handle up to ~{sub_llm_max_chars:,} characters "
        f"(~100K tokens). Character-to-token ratio for this document: ~{chars_per_token:.1f} chars/token."
    )
    return base_prompt + metadata


# =============================================================================
# RLM iteration loop
# =============================================================================


def build_user_prompt(root_prompt: str, iteration: int) -> str:
    """Build the user prompt for a given iteration (mirrors rlm/utils/prompts.py)."""
    if iteration == 0:
        return (
            "You have not interacted with the REPL environment or seen your context yet. "
            "Your next action should be to explore the context and plan your approach to "
            "generate this documentation section. Do not provide a final answer yet.\n\n"
            "REMINDER: The ```repl``` code blocks you write ARE executed automatically by the "
            "pipeline. Output from print() will appear in the NEXT iteration's context. Do not "
            "say 'the REPL must be executed' or 'I cannot execute code' — write the ```repl``` "
            "blocks and they WILL run. Do not call FINAL() with placeholder text; only call "
            "FINAL() after you have real REPL output to base the answer on.\n\n"
            f'Think step-by-step on what to do using the REPL environment to answer the '
            f'original prompt: "{root_prompt}".\n\n'
            f"Continue using the REPL environment, which has the `context` variable, and "
            f"querying sub-LLMs by writing to ```repl``` tags, and determine your answer. "
            f"Your next action:"
        )
    return (
        "The history before is your previous interactions with the REPL environment. "
        f'Think step-by-step on what to do using the REPL environment to answer the '
        f'original prompt: "{root_prompt}".\n\n'
        f"Continue using the REPL environment, which has the `context` variable, and "
        f"querying sub-LLMs by writing to ```repl``` tags, and determine your answer. "
        f"Your next action:"
    )


async def collect_client_response(client: ClaudeSDKClient) -> tuple[str, dict | None]:
    """Collect full response text and result info from a ClaudeSDKClient turn."""
    response_text = ""
    result_info = None

    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    response_text += block.text
        elif isinstance(message, ResultMessage):
            result_info = {
                "usage": message.usage,
                "total_cost_usd": message.total_cost_usd,
                "duration_ms": message.duration_ms,
                "duration_api_ms": message.duration_api_ms,
                "is_error": message.is_error,
                "num_turns": message.num_turns,
                "session_id": message.session_id,
            }
            if message.is_error:
                raise RuntimeError(
                    f"Claude returned error: {message.result or response_text}"
                )

    return response_text, result_info


async def run_rlm_section(
    repl: PipelineREPL,
    root_prompt: str,
    llm_config: dict,
    max_iterations: int,
    context_length: int,
    log_dir: Path,
    section_id: str,
    sub_llm_max_chars: int = 630_000,
    chars_per_token: float = 3.5,
) -> tuple[str, dict]:
    """
    Run the RLM iteration loop for a single documentation section.

    Uses ClaudeSDKClient for multi-turn root LLM conversation (matching the
    original RLM's structured message history in rlm/core/rlm.py:217-295):
    - ClaudeSDKClient maintains native turn boundaries (system/assistant/user)
    - No message history flattening — prior turns are remembered by the session
    - Code execution results are sent as the next user message
    - Sub-LLM calls within REPL code use query() via the background event loop

    Writes an RLM-style JSONL trajectory log (modeled after rlm/logger/rlm_logger.py)
    with per-iteration entries capturing:
    - Root LLM prompt/response with timing, cost, and token usage
    - Code blocks with execution results (stdout/stderr)
    - Full sub-LLM call details (prompt, response, model, cost, duration, usage)

    Returns:
        (final_text, stats_dict)
    """
    max_result_chars = 20000

    # ---- Trajectory logger setup (JSONL, one entry per iteration) ----
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_id = str(uuid.uuid4())[:8]
    trajectory_path = log_dir / f"{section_id}_trajectory_{ts}_{run_id}.jsonl"

    def _log_entry(entry: dict):
        with open(trajectory_path, "a", encoding="utf-8") as f:
            json.dump(entry, f, default=str)
            f.write("\n")

    _log_entry({
        "type": "metadata",
        "timestamp": datetime.now().isoformat(),
        "section_id": section_id,
        "root_model": llm_config.get("root_model"),
        "sub_model": llm_config.get("sub_model"),
        "max_iterations": max_iterations,
        "context_length": context_length,
        "max_output_tokens": llm_config.get("max_output_tokens"),
        "max_thinking_tokens": llm_config.get("max_thinking_tokens"),
        "root_prompt": root_prompt,
        "chars_per_token": chars_per_token,
        "sub_llm_max_chars": sub_llm_max_chars,
    })

    # ---- Build system prompt with dynamic context metadata ----
    system_prompt = build_system_prompt(
        PIPELINE_SYSTEM_PROMPT, context_length, sub_llm_max_chars, chars_per_token
    )

    # Root LLM options — no betas needed since context lives in REPL, not in prompt
    opts: dict = {
        "system_prompt": system_prompt,
        "allowed_tools": [],
        "disallowed_tools": DISALLOWED_TOOLS,
    }
    if llm_config.get("root_model"):
        opts["model"] = llm_config["root_model"]
    if llm_config.get("max_thinking_tokens"):
        opts["max_thinking_tokens"] = llm_config["max_thinking_tokens"]
    if llm_config.get("max_output_tokens"):
        opts["env"] = {"CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(llm_config["max_output_tokens"])}

    options = ClaudeAgentOptions(**opts)

    # Code execution results from previous iteration, to prepend to next user message
    pending_results: list[dict] | None = None

    async with ClaudeSDKClient(options=options) as client:
        for iteration in range(max_iterations):
            iter_start = time.time()
            print(f"\n  --- Iteration {iteration + 1}/{max_iterations} ---")

            # 1. Build user prompt for this iteration
            user_prompt = build_user_prompt(root_prompt, iteration)

            # 2. Combine pending code results with user prompt into one user message.
            #    ClaudeSDKClient remembers prior turns natively — no flattening needed.
            if pending_results:
                result_parts = []
                for er in pending_results:
                    result_parts.append(
                        f"Code executed:\n```python\n{er['code']}\n```\n\n"
                        f"REPL output:\n{er['display_result']}"
                    )
                message = "\n\n".join(result_parts) + "\n\n" + user_prompt
            else:
                message = user_prompt

            # 3. Send to root LLM via ClaudeSDKClient (multi-turn session)
            root_start = time.time()
            try:
                await client.query(message)
                response_text, result_info = await collect_client_response(client)
                root_elapsed = time.time() - root_start
                root_cost = (result_info or {}).get("total_cost_usd") or 0
                print(f"    Root LLM responded ({root_elapsed:.1f}s, "
                      f"{len(response_text):,} chars, ${root_cost:.4f})")
            except Exception as e:
                root_elapsed = time.time() - root_start
                print(f"    Root LLM ERROR ({root_elapsed:.1f}s): {str(e)[:200]}")
                _log_entry({
                    "type": "iteration",
                    "iteration": iteration + 1,
                    "timestamp": datetime.now().isoformat(),
                    "user_message_length": len(message),
                    "root_error": str(e)[:500],
                    "root_duration_s": round(root_elapsed, 2),
                    "code_blocks": [],
                    "final_answer_found": False,
                    "iteration_time_s": round(time.time() - iter_start, 2),
                })
                pending_results = None
                continue

            # 4. Extract ```repl``` code blocks
            code_blocks = find_code_blocks(response_text)
            print(f"    Found {len(code_blocks)} code block(s)")

            # 5. Execute each code block in the REPL
            execution_results = []
            logged_code_blocks = []
            for i, code in enumerate(code_blocks):
                result = repl.execute_code(code)
                exec_elapsed = result["execution_time"]
                result_str = format_execution_result(result)

                # Truncate long results for the next prompt (matching rlm/utils/parsing.py:87-91)
                display_result = result_str
                if len(display_result) > max_result_chars:
                    display_result = (
                        display_result[:max_result_chars]
                        + f"... + [{len(display_result) - max_result_chars} chars...]"
                    )

                execution_results.append({
                    "code": code,
                    "display_result": display_result,
                })

                # Trajectory log entry for this code block
                logged_code_blocks.append({
                    "code": code,
                    "stdout": result["stdout"],
                    "stderr": result["stderr"],
                    "execution_time_s": round(exec_elapsed, 2),
                    "sub_calls": result["sub_calls"],
                    "sub_call_count": len(result["sub_calls"]),
                })

                # Console output with sub-call count
                sub_count = len(result["sub_calls"])
                sub_info = f" | {sub_count} sub-call(s)" if sub_count else ""
                preview = result_str[:200].replace("\n", " ")
                print(f"    Code block {i+1}: {exec_elapsed:.1f}s{sub_info} | {preview}...")

            # 6. Check for FINAL/FINAL_VAR
            final_answer = find_final_answer(response_text, repl=repl)
            final_found = final_answer is not None

            # 7. Log this iteration to trajectory JSONL
            iter_elapsed = time.time() - iter_start
            _log_entry({
                "type": "iteration",
                "iteration": iteration + 1,
                "timestamp": datetime.now().isoformat(),
                "user_message": message,
                "user_message_length": len(message),
                "root_response": response_text,
                "root_response_length": len(response_text),
                "root_cost_usd": root_cost,
                "root_duration_s": round(root_elapsed, 2),
                "root_usage": (result_info or {}).get("usage"),
                "code_blocks": logged_code_blocks,
                "final_answer_found": final_found,
                "iteration_time_s": round(iter_elapsed, 2),
            })

            if final_found:
                if final_answer and final_answer.startswith("Error: Variable"):
                    # FINAL_VAR failed — variable doesn't exist; continue iterating
                    print(f"    FINAL_VAR error at iteration {iteration + 1}, continuing...")
                    continue
                print(f"    FINAL answer found at iteration {iteration + 1}")
                repl_stats = repl.get_stats()
                return final_answer, {
                    "iterations": iteration + 1,
                    "root_llm_calls": iteration + 1,
                    **repl_stats,
                    "trajectory_log": str(trajectory_path),
                }

            # 8. Store code results for next iteration's user message
            pending_results = execution_results if execution_results else None

        # Max iterations exhausted — send one forced "provide FINAL now" prompt
        print(f"\n  Max iterations ({max_iterations}) reached, forcing final answer...")
        forced_prompt = (
            "You have reached the maximum number of iterations. Provide your final answer NOW "
            "using FINAL_VAR(variable_name) or FINAL(content). Include ONLY information you have "
            "already extracted and verified from the source data. For any template sub-section you "
            "could not fill from the source data, write 'Not available in source analysis.' "
            "Do NOT invent content to fill gaps."
        )

        try:
            await client.query(forced_prompt)
            response_text, result_info = await collect_client_response(client)

            final_answer = find_final_answer(response_text, repl=repl)
            _log_entry({
                "type": "iteration",
                "iteration": max_iterations + 1,
                "timestamp": datetime.now().isoformat(),
                "note": "forced_final",
                "user_message": forced_prompt,
                "root_response": response_text,
                "root_response_length": len(response_text),
                "root_cost_usd": (result_info or {}).get("total_cost_usd") or 0,
                "root_usage": (result_info or {}).get("usage"),
                "code_blocks": [],
                "final_answer_found": final_answer is not None,
            })

            # If FINAL_VAR returned a "variable not found" error, treat it as if no FINAL was
            # provided — fall back to raw response rather than writing the error to the doc.
            if final_answer is not None and not (
                isinstance(final_answer, str) and final_answer.startswith("Error: Variable")
            ):
                repl_stats = repl.get_stats()
                return final_answer, {
                    "iterations": max_iterations + 1,
                    "root_llm_calls": max_iterations + 1,
                    **repl_stats,
                    "trajectory_log": str(trajectory_path),
                }

            # No valid FINAL — use the raw response as a last resort, stripping any
            # FINAL_VAR(...) or FINAL(...) markers that would otherwise leak into output.
            cleaned_response = re.sub(
                r"^\s*FINAL(?:_VAR)?\s*\([^)]*\)\s*$", "", response_text,
                flags=re.MULTILINE,
            ).strip()
            if isinstance(final_answer, str) and final_answer.startswith("Error: Variable"):
                print(f"    Forced FINAL_VAR failed (variable not found); using raw response as fallback")
            repl_stats = repl.get_stats()
            return cleaned_response, {
                "iterations": max_iterations + 1,
                "root_llm_calls": max_iterations + 1,
                **repl_stats,
                "trajectory_log": str(trajectory_path),
            }

        except Exception as e:
            print(f"    Forced final answer ERROR: {str(e)[:200]}")
            _log_entry({
                "type": "iteration",
                "iteration": max_iterations + 1,
                "timestamp": datetime.now().isoformat(),
                "note": "forced_final_error",
                "root_error": str(e)[:500],
                "code_blocks": [],
                "final_answer_found": False,
            })
            repl_stats = repl.get_stats()
            return (
                f"*Section generation failed after {max_iterations} iterations.*\n\n**Error**: {e}",
                {
                    "iterations": max_iterations + 1,
                    "root_llm_calls": max_iterations + 1,
                    **repl_stats,
                    "trajectory_log": str(trajectory_path),
                },
            )


# =============================================================================
# Data loading
# =============================================================================


def load_template(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_code_explanation(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_all_metadata(cfg: dict) -> dict:
    """Load all configured metadata files. Returns {name: parsed_json, ...}.

    Missing files are skipped with a warning. An empty metadata config returns {}.
    """
    metadata_paths: dict[str, Path] = cfg.get("metadata_paths", {})
    if not metadata_paths:
        print("  No metadata configured — continuing without metadata.")
        return {}

    print("Loading metadata...")
    result: dict = {}
    for name, path in metadata_paths.items():
        if not path.exists():
            print(f"  WARNING: {name} not found at {path} — skipping")
            continue
        result[name] = load_json(path)
        print(f"  {name}: {os.path.getsize(path):,} bytes")

    if not result:
        print("  No metadata files found — continuing without metadata.")
    return result


# =============================================================================
# Template section extraction
# =============================================================================


def get_section_instruction(template: dict, section_id: str) -> str:
    sections = template.get("sections", [])
    for section in sections:
        if section.get("id") == section_id:
            return _format_section_instruction(section)
    return f"Generate content for the '{section_id}' section."


def get_section_template(template: dict, section_id: str) -> str:
    """Return the per-section output template (the markdown shape with
    placeholders) from template.yaml. Used by the planner's synthesis step."""
    for section in template.get("sections", []):
        if section.get("id") == section_id:
            return section.get("template", "") or ""
    return ""


def _format_section_instruction(section: dict, depth: int = 0) -> str:
    parts = []
    prefix = "#" * (depth + 2)
    title = section.get("title", section.get("id", ""))
    parts.append(f"{prefix} {title}")
    if instruction := section.get("instruction"):
        parts.append(instruction.strip())
    if template := section.get("template"):
        parts.append(f"Output template:\n{template.strip()}")
    for sub in section.get("sections", []):
        parts.append(_format_section_instruction(sub, depth + 1))
    return "\n\n".join(parts)


# =============================================================================
# Document header (static)
# =============================================================================


def generate_document_header(cfg: dict) -> str:
    program_name = cfg["program_name"]
    source_file = cfg["source_file"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""# {program_name} - Code Documentation

## Document Information

**Generated**: {timestamp}
**Program ID**: {program_name}
**Source File**: {source_file}
**Metadata Sources**: {', '.join(cfg.get('metadata_paths', {}).keys()) or 'None configured'}

---
"""


# =============================================================================
# Section processing (per-section entry point)
# =============================================================================


async def process_section(
    cfg: dict,
    section_id: str,
    section_title: str,
    instruction: str,
    code_explanation: str,
    metadata: dict,
    sub_llm_max_chars: int = 630_000,
    chars_per_token: float = 3.5,
) -> str:
    """
    Process a documentation section using the RLM REPL pattern.

    1. Create fresh PipelineREPL
    2. Load variables: context, metadata, section_instruction, section_title, program_name
    3. Call run_rlm_section() → returns (final_text, stats)
    4. Log stats to JSON
    """
    program_name = cfg["program_name"]
    llm_config = cfg["llm"]
    log_dir = cfg["log_dir"]
    max_iterations = llm_config["max_iterations"]

    print(f"\n{'='*70}")
    print(f"Processing: {section_title} ({section_id})")
    print(f"{'='*70}")
    print(f"  Max iterations: {max_iterations}")
    print(f"  Context size: {len(code_explanation):,} chars")

    section_start = time.time()

    # 1. Create fresh REPL
    repl = PipelineREPL(llm_config=llm_config)

    try:
        # 2. Load variables into REPL
        # TODO: When PageIndex with include_text=true is available, skip loading
        # the full code_explanation into context — it's redundant with page_index nodes.
        repl.add_context(code_explanation, "context")
        repl.add_context(metadata, "metadata")
        repl.add_context(instruction, "section_instruction")
        repl.add_context(section_title, "section_title")
        repl.add_context(program_name, "program_name")

        # 3. Run RLM iteration loop
        root_prompt = (
            f"Generate the '{section_title}' section of documentation for the COBOL program "
            f"{program_name}. Follow the section_instruction variable for the required format "
            f"and content. Use the context variable (detailed code explanation) and metadata "
            f"variable (structured analysis) as your information sources."
        )

        # Optional λ-RLM plan hint — appended to the root prompt so the LLM
        # starts from the right combinator chain. See PIPELINE_SYSTEM_PROMPT
        # section A1 for the full library.
        plan = (cfg.get("section_plans") or {}).get(section_id)
        plan_hints = {
            "summarise": (
                "Suggested chain (summarise): "
                "parts = llm_query_batched([f'Summarise: {b[\"text\"]}' for b in FILTER(..., blocks)]); "
                "FINAL(REDUCE_CONCAT(parts))."
            ),
            "search": (
                "Suggested chain (search): "
                "hits = FILTER(predicate, blocks); "
                "findings = llm_query_batched([f'Extract: {b[\"text\"]}' for b in hits]); "
                "FINAL(REDUCE_CONCAT(findings))."
            ),
            "pairwise": (
                "Suggested chain (pairwise): "
                "pairs = CROSS(callers, callees); "
                "edges = llm_query_batched([f'Relate {a} -> {b}' for a, b in pairs]); "
                "FINAL(REDUCE_CONCAT(edges))."
            ),
        }
        if plan in plan_hints:
            root_prompt += "\n\n" + plan_hints[plan]

        result, stats = await run_rlm_section(
            repl=repl,
            root_prompt=root_prompt,
            llm_config=llm_config,
            max_iterations=max_iterations,
            context_length=len(code_explanation),
            log_dir=log_dir,
            section_id=section_id,
            sub_llm_max_chars=sub_llm_max_chars,
            chars_per_token=chars_per_token,
        )
    finally:
        repl.cleanup()

    total_elapsed = time.time() - section_start
    total_cost = stats.get("sub_llm_cost_usd", 0)
    print(f"\n  Section '{section_title}' complete in {total_elapsed:.1f}s")
    print(f"    Iterations: {stats['iterations']}")
    print(f"    Root LLM calls: {stats['root_llm_calls']}")
    print(f"    Sub-LLM calls: {stats['sub_llm_calls']}")
    print(f"    Sub-LLM cost: ${total_cost:.4f}")
    trajectory_log = stats.get("trajectory_log", "")
    if trajectory_log:
        print(f"    Trajectory: {trajectory_log}")

    # 4. Log section processing summary (alongside the JSONL trajectory)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{program_name}_{section_id}.json"
    log_data = {
        "section_id": section_id,
        "section_title": section_title,
        "timestamp": datetime.now().isoformat(),
        "total_elapsed_s": round(total_elapsed, 1),
        "iterations": stats["iterations"],
        "root_llm_calls": stats["root_llm_calls"],
        "sub_llm_calls": stats["sub_llm_calls"],
        "sub_llm_cost_usd": round(total_cost, 4),
        "result_size": len(result),
        "root_model": llm_config["root_model"],
        "sub_model": llm_config["sub_model"],
        "trajectory_log": trajectory_log,
        "chars_per_token": chars_per_token,
        "sub_llm_max_chars": sub_llm_max_chars,
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=2)
    print(f"  Summary: {log_path}")

    return result


# =============================================================================
# Metadata appendix (static)
# =============================================================================


def generate_metadata_appendix(metadata: dict) -> str:
    """Generate a metadata appendix from whatever metadata sources are present."""
    if not metadata:
        return "# Appendix - Metadata Summary\n\nNo metadata sources were configured.\n"

    lines = ["# Appendix - Metadata Summary\n"]

    for name, data in metadata.items():
        lines.append(f"## {name.replace('_', ' ').title()}\n")
        if isinstance(data, dict):
            # Show top-level keys and their sizes
            for key, value in data.items():
                if key.startswith("_"):
                    continue  # skip internal keys like _metadata
                if isinstance(value, list):
                    lines.append(f"**{key}**: {len(value)} entries")
                elif isinstance(value, dict):
                    lines.append(f"**{key}**: {len(value)} keys")
                else:
                    lines.append(f"**{key}**: {value}")
            lines.append("")
        elif isinstance(data, list):
            lines.append(f"**Entries**: {len(data)}\n")
        else:
            lines.append(f"**Value**: {data}\n")

    return "\n".join(lines) + "\n"


# =============================================================================
# Main pipeline (async)
# =============================================================================


async def run_pipeline(config_path: Path):
    """Async pipeline entry point."""
    print(f"Loading config: {config_path}")
    cfg = load_config(config_path)

    program_name = cfg["program_name"]
    print(f"\nDocumentation Pipeline (RLM REPL Pattern) - {program_name}")
    print(f"{'='*70}")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Validate inputs
    input_files = [
        (cfg["template_path"], "Template"),
        (cfg["code_explanation_path"], "Code explanation"),
    ]
    for path, label in input_files:
        if not path.exists():
            print(f"ERROR: {label} not found: {path}")
            sys.exit(1)
        print(f"  {label}: {path}")

    # Show configured metadata (validation happens in load_all_metadata)
    metadata_paths: dict = cfg.get("metadata_paths", {})
    if metadata_paths:
        print(f"  Metadata sources: {', '.join(metadata_paths.keys())}")
    else:
        print("  Metadata sources: (none configured)")

    print()

    # Print LLM settings
    llm_cfg = cfg["llm"]
    print("LLM settings:")
    print(f"  Root model:       {llm_cfg['root_model']}")
    print(f"  Sub model:        {llm_cfg['sub_model']}")
    print(f"  Max output:       {llm_cfg['max_output_tokens']}")
    print(f"  Max thinking:     {llm_cfg['max_thinking_tokens']}")
    print(f"  Max iterations:   {llm_cfg['max_iterations']}")
    print(f"  Pattern:          RLM REPL (root LLM writes code, sub-LLMs via llm_query)")
    print(f"  Root SDK:         ClaudeSDKClient (multi-turn session)")
    print(f"  Sub SDK:          claude_agent_sdk.query() (one-shot)")
    print()

    # =========================================================================
    # Step 1: PageIndex pre-processing (generate tree from code_explanation)
    # =========================================================================
    pi_cfg = cfg["pageindex"]
    pi_path = cfg["metadata_paths"].get("page_index")

    if pi_cfg["enabled"] and pi_path:
        if pi_path.exists() and not pi_cfg["regenerate"]:
            print(f"[Step 1] PageIndex tree exists, skipping: {pi_path}")
        else:
            mode = pi_cfg["mode"]
            pi_start = time.time()

            if mode == "extract":
                print(f"[Step 1] Extracting PageIndex tree (zero-LLM)...")
                from extract_pageindex import build_tree, count_nodes

                with open(cfg["code_explanation_path"], "r", encoding="utf-8") as f:
                    content = f.read()
                pi_result = build_tree(content)
                total_nodes = count_nodes(pi_result.get("structure", []))

                if not pi_cfg["include_text"]:
                    for chunk in pi_result.get("structure", []):
                        for block in chunk.get("nodes", []):
                            block.pop("text", None)

            elif mode == "llm":
                print(f"[Step 1] Generating PageIndex tree via LLM ({pi_cfg['model']})...")
                from preprocess_pageindex import (build_pageindex_tree,
                                                  count_tree_nodes)

                pi_result = build_pageindex_tree(
                    md_path=str(cfg["code_explanation_path"]),
                    if_summaries=True,
                    if_text=pi_cfg["include_text"],
                    if_thinning=pi_cfg["thinning"],
                    min_token_threshold=pi_cfg["min_token_threshold"],
                    model=pi_cfg["model"],
                    max_concurrent=pi_cfg["concurrency"],
                )
                total_nodes = count_tree_nodes(pi_result.get("structure", []))
            else:
                print(f"ERROR: Unknown pageindex mode: {mode}")
                sys.exit(1)

            pi_elapsed = time.time() - pi_start

            # Write PageIndex tree
            pi_path.parent.mkdir(parents=True, exist_ok=True)
            with open(pi_path, "w", encoding="utf-8") as f:
                json.dump(pi_result, f, indent=2)

            print(f"  PageIndex: {total_nodes} nodes, "
                  f"{pi_path.stat().st_size:,} bytes, {pi_elapsed:.1f}s")
            print(f"  Saved to: {pi_path}")
        print()
    else:
        if not pi_cfg["enabled"]:
            print("[Step 1] PageIndex disabled, skipping")
            print()

    # =========================================================================
    # Step 2: Load inputs and run RLM REPL pipeline
    # =========================================================================
    template_data = load_template(cfg["template_path"])
    metadata = load_all_metadata(cfg)

    # Derive program_name and source_file from page_index if available
    pi = metadata.get("page_index", {})
    if pi.get("doc_name"):
        raw_name = pi["doc_name"]
        # "SequenceManager-documentation-20-03-2026" → "SequenceManager"
        clean_name = raw_name.split("-documentation")[0].split("-doc")[0]
        if clean_name:
            program_name = clean_name
            cfg["program_name"] = program_name
            print(f"  Program name (from page_index): {program_name}")
        # Prefer page_index.source_file (full path) over derived name (program only)
        if not cfg.get("source_file"):
            cfg["source_file"] = pi.get("source_file") or clean_name
            print(f"  Source file (from page_index): {cfg['source_file']}")

    # Cross-references: resolve per-file path now that source_file is known
    cross_refs_dir = cfg.get("cross_references_dir")
    if cross_refs_dir and "cross_references" not in metadata:
        sf = cfg.get("source_file", "")
        cross_ref_file = None
        if sf and "/" in sf:
            # Full path like "Sequencing/SequenceManager.cs"
            candidate = cross_refs_dir / (sf.replace("/", "__") + ".json")
            if candidate.exists():
                cross_ref_file = candidate
        if not cross_ref_file and program_name:
            # Fallback: scan dir for files matching *__{program_name}.cs.json
            matches = list(cross_refs_dir.glob(f"*__{program_name}.cs.json"))
            if len(matches) == 1:
                cross_ref_file = matches[0]
            elif len(matches) > 1:
                print(f"  WARNING: Multiple cross-ref files match {program_name}: {[m.name for m in matches]}")
                print(f"  Set source_file explicitly in config to disambiguate.")
        if cross_ref_file:
            print(f"  Loading cross-references: {cross_ref_file.name}")
            metadata["cross_references"] = load_json(cross_ref_file)
            cfg["metadata_paths"]["cross_references"] = cross_ref_file
        else:
            print(f"  Cross-references: no file found for {sf or program_name} in {cross_refs_dir}")

    code_explanation = load_code_explanation(cfg["code_explanation_path"])
    print(f"  Code explanation: {len(code_explanation):,} chars")

    # Token calibration — measure actual chars/token ratio for sub-LLM capacity
    print("  Calibrating token ratio...")
    chars_per_token = calibrate_token_ratio(code_explanation[:10000], llm_cfg["sub_model"])
    sub_llm_max_chars = int(100_000 * chars_per_token)  # 100K tokens, leaving headroom for Claude Code overhead

    print(f"  Chars/token ratio: {chars_per_token:.2f}")
    print(f"  Sub-LLM capacity: ~{sub_llm_max_chars:,} chars (~100K tokens)")
    print()

    # Build section order from template
    template_sections = template_data.get("sections", [])
    section_order = []
    for sec in template_sections:
        sec_id = sec.get("id")
        sec_title = sec.get("title", sec_id)
        section_order.append((sec_id, sec_title))

    llm_sections = cfg["llm_sections"]
    skip_sections = cfg["skip_sections"]

    print(f"Template has {len(section_order)} sections:")
    for sec_id, sec_title in section_order:
        status = "SKIP" if sec_id in skip_sections else "RLM"
        print(f"  [{status}] {sec_title} ({sec_id})")
    print()

    # Process sections
    pipeline_start = time.time()
    document_parts = []

    for sec_id, sec_title in section_order:
        if sec_id == "document-header":
            document_parts.append(generate_document_header(cfg))
            print("[STATIC] Document Header generated")
            continue

        if sec_id == "detailed-code-explanation":
            document_parts.append("# Detailed Code-Block Explanation\n\n")
            document_parts.append(
                "*See separate detailed-code-explanation.md file "
                "(1.1MB, too large to inline)*\n\n---\n\n"
            )
            print("[SKIP] Detailed Code-Block Explanation (reference only)")
            continue

        if sec_id == "metadata-appendix":
            document_parts.append(generate_metadata_appendix(metadata))
            print("[STATIC] Metadata Appendix generated")
            continue

        if sec_id not in llm_sections:
            print(f"[SKIP] {sec_title} ({sec_id}) - not in configured sections list")
            continue

        # Try deterministic generator first (pure Python from cross_references + page_index)
        # Falls back to RLM if generator returns None (missing required metadata).
        section_output: str | None = None
        deterministic_cfg = cfg.get("deterministic_sections") or []
        if sec_id in deterministic_cfg:
            import deterministic_sections as det
            det_start = time.time()
            section_output = det.generate(
                sec_id,
                cross_references=metadata.get("cross_references"),
                page_index=metadata.get("page_index"),
                program_name=program_name,
                source_file=cfg.get("source_file", ""),
            )
            det_elapsed = time.time() - det_start
            if section_output:
                print(f"[DETERMINISTIC] {sec_title} ({sec_id}) generated in {det_elapsed*1000:.0f}ms "
                      f"— {len(section_output):,} chars, 0 LLM calls")
            else:
                print(f"[DETERMINISTIC→RLM] {sec_title} ({sec_id}) — generator returned None, falling back to RLM")

        # Try planner-driven path (λ-RLM style). The planner builds the
        # combinator chain in Python and calls the LLM only at MAP leaves +
        # an optional synthesis step. No REPL loop, no LLM-authored control
        # flow. Falls back to RLM REPL if section_id not in use_planner_for.
        use_planner_for = cfg.get("use_planner_for") or []
        if section_output is None and sec_id in use_planner_for:
            from rlm import run_planner

            instruction = get_section_instruction(template_data, sec_id)
            section_template = get_section_template(template_data, sec_id)
            pairwise_cfg = (cfg.get("pairwise_sections") or {}).get(sec_id)

            planner_start = time.time()
            _llm_cfg = cfg["llm"]

            async def _planner_llm(prompt: str) -> str:
                text, _info = await call_claude(
                    prompt,
                    model=_llm_cfg.get("sub_model"),
                    max_thinking_tokens=_llm_cfg.get("max_thinking_tokens", 0) or None,
                    max_output_tokens=_llm_cfg.get("max_output_tokens"),
                )
                return text

            section_output, planner_stats = await run_planner(
                section_id=sec_id,
                section_title=sec_title,
                instruction=instruction,
                template=section_template,
                metadata=metadata,
                llm_fn=_planner_llm,
                program_name=program_name,
                pairwise_cfg=pairwise_cfg,
            )
            planner_elapsed = time.time() - planner_start
            cross_marker = " [CROSS]" if planner_stats.used_cross else ""
            print(
                f"[PLANNER]{cross_marker} {sec_title} ({sec_id}) generated in "
                f"{planner_elapsed:.1f}s — {len(section_output):,} chars, "
                f"{planner_stats.leaf_calls} leaf + "
                f"{planner_stats.synthesis_calls} synthesis calls "
                f"({planner_stats.items_after_filter}/{planner_stats.items_total} items)"
            )

        # Fall back to RLM REPL pattern
        if section_output is None:
            instruction = get_section_instruction(template_data, sec_id)
            section_output = await process_section(
                cfg=cfg,
                section_id=sec_id,
                section_title=sec_title,
                instruction=instruction,
                code_explanation=code_explanation,
                metadata=metadata,
                sub_llm_max_chars=sub_llm_max_chars,
                chars_per_token=chars_per_token,
            )

        # Strip leading heading that duplicates section title
        stripped = section_output.lstrip()
        heading_pattern = re.compile(
            r'^#{1,2}\s*' + re.escape(sec_title) + r'\s*\n+',
            re.IGNORECASE,
        )
        stripped = heading_pattern.sub('', stripped)

        document_parts.append(f"# {sec_title}\n\n")
        document_parts.append(stripped)
        document_parts.append("\n\n---\n\n")

    # Assemble and write
    pipeline_elapsed = time.time() - pipeline_start
    final_document = "".join(document_parts)

    output_dir = cfg["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{program_name}-documentation.md"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_document)

    print(f"\n{'='*70}")
    print("Pipeline complete!")
    print(f"  Total time: {pipeline_elapsed:.1f}s")
    print(f"  Output: {output_path}")
    print(f"  Output size: {len(final_document):,} chars")
    print(f"  Logs: {cfg['log_dir']}/")
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="COBOL Documentation Pipeline using RLM REPL Pattern"
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Path to pipeline config YAML (default: {DEFAULT_CONFIG})",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    # Allow running inside another Claude Code session
    os.environ.pop("CLAUDECODE", None)

    asyncio.run(run_pipeline(config_path))


if __name__ == "__main__":
    main()
