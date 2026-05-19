"""λ-RLM-style planner: a single combinator chain runs every section.

The chain is fixed:

    Φ = M_synth ∘ REDUCE_CONCAT ∘ MAP(M, leaf_prompt) ∘ FILTER(p, items)

`items` are page_index blocks by default. For sections registered in
`pairwise_sections` (config), `items` becomes the CROSS product of two
metadata-derived lists. Otherwise `CROSS` is skipped — no overkill.

Section-specific knowledge lives entirely in YAML config and the existing
template.yaml (instruction + template per section). The planner module
contains zero hardcoded section IDs.

The LLM is invoked only at MAP leaves and at the synthesis step. It never
authors control-flow code, never sees a multi-page system prompt, and never
runs in a REPL loop.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .combinators import CROSS, FILTER, MAP, REDUCE_CONCAT

LLMFn = Callable[[str], Awaitable[str]]


# =============================================================================
# Stats
# =============================================================================


@dataclass
class PlannerStats:
    section_id: str = ""
    leaf_calls: int = 0
    synthesis_calls: int = 0
    elapsed_s: float = 0.0
    items_total: int = 0
    items_after_filter: int = 0
    used_cross: bool = False


# =============================================================================
# Helpers — pure, deterministic, no per-section knowledge
# =============================================================================


def _flatten_blocks(page_index: dict) -> list[dict]:
    out: list[dict] = []
    for chunk in (page_index or {}).get("structure", []) or []:
        for b in chunk.get("nodes", []) or []:
            out.append(b)
    return out


def _resolve_path(metadata: dict, path: str) -> Any:
    """Walk a dotted path through nested dicts. e.g.
    `_resolve_path(md, 'cross_references.cross_file_outgoing')`."""
    cur: Any = metadata
    for part in path.split("."):
        if not isinstance(cur, dict):
            return []
        cur = cur.get(part)
        if cur is None:
            return []
    return cur


# Cheap stopword list for keyword extraction. Generic, not section-specific.
_STOPWORDS = {
    "document", "documents", "documenting", "include", "describe", "details",
    "section", "sections", "the", "a", "an", "and", "or", "of", "for",
    "with", "to", "in", "on", "at", "this", "that", "these", "those",
    "any", "all", "from", "into", "is", "are", "be", "been", "have", "has",
    "by", "as", "such",
}


def _keywords_from_instruction(instruction: str) -> list[str]:
    """Extract relevance keywords from a section instruction.

    Splits on punctuation and whitespace, lowercases, removes stopwords and
    short tokens. Returns a small list. If the instruction is too generic
    (no usable keywords), returns []. The planner treats [] as 'pass all
    items through' — FILTER becomes identity for those sections.
    """
    tokens = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", instruction.lower())
    seen: set[str] = set()
    out: list[str] = []
    for t in tokens:
        if t in _STOPWORDS or len(t) < 4 or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _relevance_predicate(item: Any, keywords: list[str]) -> bool:
    """Generic predicate: item is relevant if any keyword appears in its text.
    Empty keyword list = always True (FILTER becomes identity).
    """
    if not keywords:
        return True
    haystack = json.dumps(item, default=str).lower()
    return any(kw in haystack for kw in keywords)


def _build_leaf_prompt(item: Any, section_title: str, instruction: str) -> str:
    """Generic leaf prompt — same shape for every section. The section's
    uniqueness flows in via `section_title` and `instruction`."""
    if isinstance(item, dict) and "title" in item and "text" in item:
        # PageIndex block
        return (
            f"You are extracting content for the '{section_title}' section.\n"
            f"Section instruction:\n{instruction}\n\n"
            f"Read THIS BLOCK and extract any content relevant to the section.\n"
            f"If the block contains nothing relevant, return exactly: {{}}\n\n"
            f"Block: {(item.get('title') or '')[:200]}\n"
            f"Summary: {(item.get('summary') or '')[:600]}\n"
            f"Text: {(item.get('text') or '')[:3000]}\n\n"
            f"Return a JSON object capturing the extracted content. "
            f"Use field names that match the section's needs. "
            f"Return ONLY the JSON object, no preamble or fences."
        )
    if isinstance(item, tuple) and len(item) == 2:
        # CROSS pair
        a, b = item
        return (
            f"You are extracting content for the '{section_title}' section.\n"
            f"Section instruction:\n{instruction}\n\n"
            f"Describe the relationship between these two items as it relates "
            f"to the section. If there is no meaningful relationship, return {{}}.\n\n"
            f"Item A: {json.dumps(a, default=str)[:1500]}\n"
            f"Item B: {json.dumps(b, default=str)[:1500]}\n\n"
            f"Return a JSON object. Return ONLY the JSON object."
        )
    return (
        f"You are extracting content for the '{section_title}' section.\n"
        f"Section instruction:\n{instruction}\n\n"
        f"Extract section-relevant content from this item:\n"
        f"{json.dumps(item, default=str)[:3000]}\n\n"
        f"Return a JSON object. Return ONLY the JSON object."
    )


def _build_synth_prompt(
    findings: str, section_title: str, instruction: str, template: str, program_name: str
) -> str:
    """Generic synthesis prompt — same shape for every section."""
    return (
        f"You are composing the '{section_title}' section of code documentation "
        f"for the program {program_name}.\n\n"
        f"Section instruction:\n{instruction}\n\n"
        f"Section output template (fill the placeholders, preserve markdown structure):\n"
        f"{template}\n\n"
        f"Findings extracted from individual blocks/items:\n"
        f"{findings}\n\n"
        f"Compose the section markdown. Use ONLY the findings — do not invent "
        f"content. If a placeholder has no supporting findings, write an explicit "
        f"statement like 'None present in this file' for that placeholder. "
        f"Return ONLY the markdown for the section, starting with the '#' heading. "
        f"No preamble, no fences."
    )


def _strip_code_fences(s: str) -> str:
    return re.sub(r"^```[a-zA-Z]*\s*\n?|\n?```\s*$", "", s.strip(), flags=re.MULTILINE)


def _safe_parse_json(s: str) -> Any:
    cleaned = _strip_code_fences(s)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"raw": cleaned[:800]}


async def _gather_with_concurrency(coros, limit: int):
    sem = asyncio.Semaphore(limit)

    async def _run(c):
        async with sem:
            return await c

    return await asyncio.gather(*[_run(c) for c in coros])


# =============================================================================
# The single chain
# =============================================================================


async def run_planner(
    section_id: str,
    section_title: str,
    instruction: str,
    template: str,
    metadata: dict,
    llm_fn: LLMFn,
    program_name: str = "",
    pairwise_cfg: dict | None = None,
    leaf_concurrency: int = 4,
) -> tuple[str, PlannerStats]:
    """Run Φ for one section. Same chain shape regardless of section.

    Args:
        section_id, section_title, instruction, template: from template.yaml.
        metadata: the pipeline's metadata dict (page_index, cross_references, ...).
        llm_fn: async leaf-LLM call. Takes a prompt, returns text.
        pairwise_cfg: optional dict like {"a": "<dotted.path>", "b": "<dotted.path>"}.
            If present, items become the CROSS of the two referenced lists.
            If absent, items are page_index blocks. Caller passes
            cfg["pairwise_sections"].get(section_id) — planner sees data, not IDs.
    """
    stats = PlannerStats(section_id=section_id)
    t0 = time.time()
    try:
        # ---- items: blocks by default; CROSS-pairs if pairwise config given ----
        if pairwise_cfg:
            a_list = list(_resolve_path(metadata, pairwise_cfg["a"]) or [])
            b_list = list(_resolve_path(metadata, pairwise_cfg["b"]) or [])
            items: list[Any] = list(CROSS(a_list, b_list))
            stats.used_cross = True
        else:
            items = list(_flatten_blocks(metadata.get("page_index") or {}))

        stats.items_total = len(items)

        if not items:
            # Nothing to operate on — return a minimal stub the user can recognise.
            stats.elapsed_s = time.time() - t0
            return (
                f"# {section_title}\n\n"
                f"_No items available to populate this section "
                f"(items_total=0)._\n",
                stats,
            )

        # ---- FILTER: derive predicate from the section instruction itself ----
        keywords = _keywords_from_instruction(instruction)
        filtered = list(FILTER(lambda x: _relevance_predicate(x, keywords), items))
        if not filtered:
            # Predicate excluded everything; fall back to all items so we don't
            # produce an empty section.
            filtered = items
        stats.items_after_filter = len(filtered)

        # ---- MAP: per-item leaf prompts, parallel ----
        leaf_prompts = MAP(
            lambda x: _build_leaf_prompt(x, section_title, instruction),
            filtered,
        )
        findings_raw = await _gather_with_concurrency(
            [llm_fn(p) for p in leaf_prompts], leaf_concurrency
        )
        stats.leaf_calls += len(findings_raw)

        # Parse + drop empty findings
        parsed = []
        for f in findings_raw:
            obj = _safe_parse_json(f)
            if obj and obj != {} and obj != {"raw": ""}:
                parsed.append(obj)

        # ---- REDUCE_CONCAT: fold parsed findings into one text blob ----
        findings_text = REDUCE_CONCAT(
            [json.dumps(p, indent=2, default=str) for p in parsed],
            sep="\n---\n",
        ) or "(no findings extracted)"

        # ---- M_synth: single synthesis call ----
        synth_prompt = _build_synth_prompt(
            findings_text, section_title, instruction, template, program_name
        )
        final = await llm_fn(synth_prompt)
        stats.synthesis_calls += 1
        return _strip_code_fences(final), stats
    finally:
        stats.elapsed_s = time.time() - t0
