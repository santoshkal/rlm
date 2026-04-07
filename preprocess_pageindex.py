#!/usr/bin/env python3
"""
Pre-process a markdown code explanation into a PageIndex tree for the RLM pipeline.

Uses PageIndex's structural functions (header parsing, tree building, thinning) and
generates summaries using Claude via claude_agent_sdk.query() instead of OpenAI.

The output tree can be supplied as a `page_index` metadata source, giving the root
LLM a navigable map of the code explanation instead of brute-force splitting.

Usage:
    python demo/preprocess_pageindex.py INPUT.md [OUTPUT.json]
    python demo/preprocess_pageindex.py INPUT.md                # → INPUT.pageindex.json
    python demo/preprocess_pageindex.py INPUT.md --no-summaries # structure only, fast

Requires:
    PageIndex project at ~/PageIndex (or set PAGEINDEX_PATH env var)
    claude-agent-sdk (for summary generation)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# PageIndex imports (structural functions only — no OpenAI dependency)
# ---------------------------------------------------------------------------

PAGEINDEX_PATH = os.environ.get("PAGEINDEX_PATH", os.path.expanduser("~/PageIndex"))


def _import_pageindex():
    """Import PageIndex structural functions, bypassing __init__.py to avoid heavy deps."""
    if not Path(PAGEINDEX_PATH).exists():
        print(f"ERROR: PageIndex not found at {PAGEINDEX_PATH}")
        print("  Set PAGEINDEX_PATH env var or clone PageIndex to ~/PageIndex")
        sys.exit(1)

    import importlib.util
    from unittest.mock import MagicMock

    # Stub out heavy deps that utils.py imports at top level but we don't need
    for mod_name in ("tiktoken", "pymupdf", "PyPDF2", "openai"):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = MagicMock()

    def _load_module(name: str, filepath: str):
        spec = importlib.util.spec_from_file_location(name, filepath)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    pkg_dir = Path(PAGEINDEX_PATH) / "pageindex"

    # Load utils first (page_index_md does `from utils import *` as fallback)
    utils_mod = _load_module("utils", str(pkg_dir / "utils.py"))
    md_mod = _load_module("pageindex_md", str(pkg_dir / "page_index_md.py"))

    return {
        "extract_nodes_from_markdown": md_mod.extract_nodes_from_markdown,
        "extract_node_text_content": md_mod.extract_node_text_content,
        "update_node_list_with_text_token_count": md_mod.update_node_list_with_text_token_count,
        "tree_thinning_for_index": md_mod.tree_thinning_for_index,
        "build_tree_from_nodes": md_mod.build_tree_from_nodes,
        "clean_tree_for_output": md_mod.clean_tree_for_output,
        "write_node_id": utils_mod.write_node_id,
        "format_structure": utils_mod.format_structure,
        "structure_to_list": utils_mod.structure_to_list,
        "create_clean_structure_for_description": utils_mod.create_clean_structure_for_description,
    }


# ---------------------------------------------------------------------------
# Summary generation via Claude (replaces PageIndex's OpenAI calls)
# ---------------------------------------------------------------------------

SUMMARY_PROMPT = (
    "You are given a part of a document. Generate a concise description of the "
    "main points covered in this partial document.\n\n"
    "Partial Document Text: {text}\n\n"
    "Directly return the description, do not include any other text."
)

DOC_DESCRIPTION_PROMPT = (
    "You are an expert in generating descriptions for a document. "
    "You are given the structure of a document. Generate a one-sentence description "
    "that makes it easy to distinguish this document from others.\n\n"
    "Document Structure: {structure}\n\n"
    "Directly return the description, do not include any other text."
)


def _call_claude(prompt: str, model: str) -> str:
    """Call Claude CLI directly via subprocess. Simple, synchronous, no async needed."""
    result = subprocess.run(
        ["claude", "--model", model, "--print", "-p", prompt],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Claude CLI error (exit {result.returncode}): {result.stderr[:500]}")
    return result.stdout.strip()


def generate_summaries_claude(
    structure: list,
    structure_to_list_fn,
    model: str,
) -> list:
    """Generate summaries for all nodes using Claude CLI, sequentially."""
    nodes = structure_to_list_fn(structure)
    total = len(nodes)

    for i, node in enumerate(nodes):
        text = node.get("text", "")
        if not text.strip():
            continue

        prompt = SUMMARY_PROMPT.format(text=text)
        summary = _call_claude(prompt, model)

        if summary:
            if not node.get("nodes"):
                node["summary"] = summary
            else:
                node["prefix_summary"] = summary

        print(f"    [{i+1}/{total}] {node.get('title', '?')[:50]}")

    return structure


# ---------------------------------------------------------------------------
# Main pipeline: markdown → PageIndex tree
# ---------------------------------------------------------------------------


def count_tree_nodes(nodes: list) -> int:
    return sum(1 + count_tree_nodes(n.get("nodes", [])) for n in nodes)


def build_pageindex_tree(
    md_path: str,
    if_thinning: bool = False,
    min_token_threshold: int = 500,
    if_summaries: bool = True,
    if_text: bool = True,
    if_doc_description: bool = False,
    model: str = "claude-sonnet-4-20250514",
) -> dict:
    """Build a PageIndex tree from a markdown file using PageIndex structure + Claude summaries."""

    pi = _import_pageindex()

    with open(md_path, "r", encoding="utf-8") as f:
        markdown_content = f.read()

    print(f"  Extracting headers from markdown...")
    node_list, markdown_lines = pi["extract_nodes_from_markdown"](markdown_content)
    print(f"  Found {len(node_list)} headers")

    print(f"  Extracting text content...")
    nodes_with_content = pi["extract_node_text_content"](node_list, markdown_lines)

    if if_thinning:
        print(f"  Computing token counts...")
        nodes_with_content = pi["update_node_list_with_text_token_count"](
            nodes_with_content, model="gpt-4o"  # tiktoken model for counting
        )
        print(f"  Thinning nodes (threshold: {min_token_threshold} tokens)...")
        before = len(nodes_with_content)
        nodes_with_content = pi["tree_thinning_for_index"](
            nodes_with_content, min_token_threshold, model="gpt-4o"
        )
        print(f"  Thinned: {before} → {len(nodes_with_content)} nodes")

    print(f"  Building tree...")
    tree_structure = pi["build_tree_from_nodes"](nodes_with_content)

    # Assign node IDs
    pi["write_node_id"](tree_structure)

    if if_summaries:
        # Include text for summary generation
        tree_structure = pi["format_structure"](
            tree_structure,
            order=["title", "node_id", "summary", "prefix_summary", "text", "line_num", "nodes"],
        )

        print(f"  Generating summaries via Claude ({model})...")
        tree_structure = generate_summaries_claude(
            tree_structure,
            pi["structure_to_list"],
            model=model,
        )

        if not if_text:
            # Remove text after summaries are generated
            tree_structure = pi["format_structure"](
                tree_structure,
                order=["title", "node_id", "summary", "prefix_summary", "line_num", "nodes"],
            )
    else:
        # No summaries — format based on text preference
        if if_text:
            tree_structure = pi["format_structure"](
                tree_structure,
                order=["title", "node_id", "text", "line_num", "nodes"],
            )
        else:
            tree_structure = pi["format_structure"](
                tree_structure,
                order=["title", "node_id", "line_num", "nodes"],
            )

    result = {
        "doc_name": Path(md_path).stem,
        "structure": tree_structure,
    }

    if if_doc_description and if_summaries:
        print(f"  Generating document description...")
        clean_structure = pi["create_clean_structure_for_description"](tree_structure)
        prompt = DOC_DESCRIPTION_PROMPT.format(structure=json.dumps(clean_structure, indent=2)[:8000])
        result["doc_description"] = _call_claude(prompt, model)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Build a PageIndex tree from a markdown code explanation (summaries via Claude)"
    )
    parser.add_argument("input", type=Path, help="Path to markdown file")
    parser.add_argument(
        "output", type=Path, nargs="?", default=None,
        help="Output JSON path (default: INPUT.pageindex.json)",
    )
    parser.add_argument("--no-summaries", action="store_true", help="Skip summary generation (fast)")
    parser.add_argument("--no-text", action="store_true", help="Exclude full text from nodes")
    parser.add_argument("--doc-description", action="store_true", help="Generate document description")
    parser.add_argument("--thinning", action="store_true", help="Enable tree thinning")
    parser.add_argument("--min-tokens", type=int, default=500, help="Thinning threshold (default: 500)")
    parser.add_argument("--model", type=str, default="claude-sonnet-4-20250514", help="Claude model for summaries")
    args = parser.parse_args()

    input_path = args.input.resolve()
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    output_path = args.output
    if output_path is None:
        output_path = input_path.with_suffix(".pageindex.json")
    else:
        output_path = output_path.resolve()

    print(f"PageIndex tree builder (Claude summaries)")
    print(f"{'='*60}")
    print(f"Input:       {input_path}")
    print(f"  Size:      {input_path.stat().st_size:,} bytes")
    print(f"Summaries:   {'no' if args.no_summaries else 'yes (' + args.model + ')'}")
    print(f"Include text: {'no' if args.no_text else 'yes'}")
    print(f"Thinning:    {'yes (threshold: ' + str(args.min_tokens) + ')' if args.thinning else 'no'}")
    print()

    start = time.time()
    result = build_pageindex_tree(
        md_path=str(input_path),
        if_thinning=args.thinning,
        min_token_threshold=args.min_tokens,
        if_summaries=not args.no_summaries,
        if_text=not args.no_text,
        if_doc_description=args.doc_description,
        model=args.model,
    )
    elapsed = time.time() - start

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    structure = result.get("structure", [])
    total_nodes = count_tree_nodes(structure)

    print(f"\nOutput:      {output_path}")
    print(f"  Size:      {output_path.stat().st_size:,} bytes")
    print(f"  Top-level: {len(structure)} sections")
    print(f"  Total:     {total_nodes} nodes")
    print(f"  Time:      {elapsed:.1f}s")
    print(f"\nAdd to pipeline-config.yaml under metadata:")
    print(f"    page_index: {output_path}")


if __name__ == "__main__":
    main()
