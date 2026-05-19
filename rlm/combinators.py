"""Pre-verified combinator library for the RLM REPL.

Inspired by λ-RLM (arXiv 2603.20105). These four combinators give the root LLM
a small, trusted vocabulary for the patterns our pipeline actually uses:

    MAP            — fan-out a function across a list  (every section)
    FILTER         — keep items matching a predicate    (retrieval, error-handling)
    REDUCE_CONCAT  — fold a list of strings into one    (final aggregation)
    CROSS          — Cartesian product                  (pairwise sections)

The only neural primitive (`M` in the paper) is `llm_query`, which is already
registered by `PipelineREPL.__init__`. These functions are deterministic, side-
effect-free, and total — they cannot raise unexpected runtime errors when given
well-typed inputs.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")
U = TypeVar("U")


def MAP(fn: Callable[[T], U], items: Iterable[T]) -> list[U]:
    """Apply `fn` to each element of `items` and return the results as a list.

    Equivalent to `[fn(x) for x in items]`. Use this for the dominant pattern
    of "iterate over PageIndex blocks → llm_query each":

        summaries = MAP(lambda b: llm_query(f"Summarise: {b['text']}"), blocks)

    For independent llm_query calls, prefer `llm_query_batched` for parallelism;
    `MAP(llm_query, ...)` is sequential.
    """
    return [fn(x) for x in items]


def FILTER(predicate: Callable[[T], bool], items: Iterable[T]) -> list[T]:
    """Keep only the elements of `items` for which `predicate(x)` is truthy.

    Equivalent to `[x for x in items if predicate(x)]`. Use this for retrieval
    and relevance filtering:

        relevant = FILTER(lambda b: "error" in b.get("tags", []), blocks)
    """
    return [x for x in items if predicate(x)]


def REDUCE_CONCAT(items: Sequence[Any], sep: str = "\n\n") -> str:
    """Join a sequence of strings into a single string with `sep` between them.

    Non-string items are coerced via `str()`. Empty input returns "". Use this
    as the final aggregation step in a section:

        FINAL(REDUCE_CONCAT(part_summaries))
        FINAL(REDUCE_CONCAT(rows, sep="\\n"))
    """
    if not items:
        return ""
    return sep.join(x if isinstance(x, str) else str(x) for x in items)


def CROSS(a: Iterable[T], b: Iterable[U]) -> list[tuple[T, U]]:
    """Return the Cartesian product `[(a_i, b_j) for a_i in a for b_j in b]`.

    Use this for pairwise sections (e.g., inter-program-communication) where
    every caller must be considered against every callee:

        pairs = CROSS(callers, callees)
        edges = MAP(lambda p: llm_query(f"Relate {p[0]} -> {p[1]}"), pairs)
    """
    a_list = list(a)
    b_list = list(b)
    return [(x, y) for x in a_list for y in b_list]


def register_in_repl(globals_dict: dict) -> None:
    """Inject all combinators into a PipelineREPL.globals dict.

    Call this once per REPL after construction. The combinators become
    available to root-LLM-authored code as top-level names.
    """
    globals_dict["MAP"] = MAP
    globals_dict["FILTER"] = FILTER
    globals_dict["REDUCE_CONCAT"] = REDUCE_CONCAT
    globals_dict["CROSS"] = CROSS
