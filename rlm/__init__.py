"""Demo-local λ-RLM extensions: pre-verified combinator library + planner."""

from .combinators import (
    CROSS,
    FILTER,
    MAP,
    REDUCE_CONCAT,
    register_in_repl,
)
from .planner import PlannerStats, run_planner

__all__ = [
    "MAP",
    "FILTER",
    "REDUCE_CONCAT",
    "CROSS",
    "register_in_repl",
    "PlannerStats",
    "run_planner",
]
