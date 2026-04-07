#!/usr/bin/env python3
"""
Preprocess SuperBol CFG metadata into a compact, structured format for the pipeline.

Reads the raw SuperBol CFG JSON (which can be large and verbose) and produces a
compact JSON that preserves all meaningful information while being small enough
to pass directly to sub-LLMs as context.

Transformations:
  1. Drop `edges` array (redundant — it's just `performs + gotos` combined)
  2. Group `performs` by caller→callee pair, collecting source line numbers
  3. Group `gotos` by caller→callee pair, collecting source line numbers
  4. Clean up node names (map sequence-number labels to readable names)
  5. Keep `calls` and `dynamic_calls` as-is (already small)
  6. Drop empty arrays (copybooks, entry_points, external_data, file_sharing if [])
  7. Add summary statistics

Works on any program's SuperBol CFG output, not hardcoded to any specific file.

Usage:
    python demo/preprocess_metadata.py INPUT_CFG.json OUTPUT_CFG.json
    python demo/preprocess_metadata.py INPUT_CFG.json  # writes to INPUT_CFG.preprocessed.json
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def clean_node_name(raw_name: str) -> str:
    """
    Clean up SuperBol's node naming convention.

    SuperBol labels nodes as "SEQNUM*NAME" (e.g., "000026*REMARKS") or bare
    sequence numbers (e.g., "000070"). This function extracts the meaningful
    part while preserving the sequence number for traceability.

    Args:
        raw_name: The raw node name from SuperBol CFG.

    Returns:
        A cleaned name like "REMARKS (seq 000026)" or "section@000070".
    """
    if "*" in raw_name:
        seq, name = raw_name.split("*", 1)
        return name
    # Bare sequence number — no human-readable name available
    return raw_name


def group_edges(edge_list: list[dict]) -> dict:
    """
    Group a list of edges (performs or gotos) by caller→callee pair.

    Input:  [{"from": "A", "to": "B", "line": 100}, {"from": "A", "to": "B", "line": 200}, ...]
    Output: {"A": {"B": [100, 200], "C": [300]}, ...}

    Also returns a flat deduplicated list for compact representation.
    """
    grouped: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))

    for edge in edge_list:
        caller = clean_node_name(edge["from"])
        callee = edge["to"]
        line = edge.get("line")
        if line is not None:
            grouped[caller][callee].append(line)
        else:
            # Some edges may not have line numbers
            if not grouped[caller][callee]:
                grouped[caller][callee] = []

    # Sort line numbers within each pair
    result = {}
    for caller, callees in sorted(grouped.items()):
        result[caller] = {}
        for callee, lines in sorted(callees.items()):
            result[caller][callee] = sorted(set(lines))

    return result


def build_call_list(calls: list[dict]) -> list[dict]:
    """Clean up the calls list (external CALL statements)."""
    cleaned = []
    for call in calls:
        cleaned.append({
            "from": clean_node_name(call["from"]),
            "to": call["to"],
            "line": call.get("line"),
        })
    return cleaned


def build_dynamic_calls(dynamic_calls: list[dict]) -> list[dict]:
    """Clean up dynamic calls list."""
    cleaned = []
    for call in dynamic_calls:
        cleaned.append({
            "from": clean_node_name(call["from"]),
            "variable": call.get("variable"),
            "line": call.get("line"),
        })
    return cleaned


def build_node_index(nodes: list[dict]) -> list[dict]:
    """
    Build a clean node index with readable names.

    Nodes represent the structural anchor points (paragraphs, sections) in the
    program's control flow graph.
    """
    cleaned = []
    for node in nodes:
        raw_name = node.get("name", "")
        cleaned.append({
            "name": clean_node_name(raw_name),
            "raw_label": raw_name,
            "type": node.get("type", "unknown"),
            "line": node.get("line"),
        })
    return cleaned


def compute_statistics(
    nodes: list[dict],
    performs_grouped: dict,
    gotos_grouped: dict,
    calls: list[dict],
    dynamic_calls: list[dict],
) -> dict:
    """Compute summary statistics for the preprocessed CFG."""
    # Count unique perform/goto relationships
    unique_performs = sum(
        len(callees) for callees in performs_grouped.values()
    )
    total_perform_instances = sum(
        len(lines) for callees in performs_grouped.values()
        for lines in callees.values()
    )
    unique_gotos = sum(
        len(targets) for targets in gotos_grouped.values()
    )
    total_goto_instances = sum(
        len(lines) for targets in gotos_grouped.values()
        for lines in targets.values()
    )

    # Identify all unique paragraph/section targets (callees that aren't in callers)
    all_perform_targets = set()
    all_goto_targets = set()
    all_callers = set()
    for caller, callees in performs_grouped.items():
        all_callers.add(caller)
        all_perform_targets.update(callees.keys())
    for caller, targets in gotos_grouped.items():
        all_callers.add(caller)
        all_goto_targets.update(targets.keys())

    return {
        "node_count": len(nodes),
        "unique_perform_relationships": unique_performs,
        "total_perform_statements": total_perform_instances,
        "unique_goto_relationships": unique_gotos,
        "total_goto_statements": total_goto_instances,
        "external_calls": len(calls),
        "dynamic_calls": len(dynamic_calls),
        "unique_callers": len(all_callers),
        "unique_perform_targets": len(all_perform_targets),
        "unique_goto_targets": len(all_goto_targets),
    }


def preprocess_superbol_cfg(raw: dict) -> dict:
    """
    Transform raw SuperBol CFG into compact preprocessed format.

    Args:
        raw: The raw SuperBol CFG JSON as a dict.

    Returns:
        A compact, restructured dict ready for pipeline consumption.
    """
    nodes = raw.get("nodes", [])
    performs = raw.get("performs", [])
    gotos = raw.get("gotos", [])
    calls = raw.get("calls", [])
    dynamic_calls = raw.get("dynamic_calls", [])

    # Core transformations
    node_index = build_node_index(nodes)
    performs_grouped = group_edges(performs)
    gotos_grouped = group_edges(gotos)
    calls_cleaned = build_call_list(calls)
    dynamic_calls_cleaned = build_dynamic_calls(dynamic_calls)

    # Statistics
    stats = compute_statistics(
        nodes, performs_grouped, gotos_grouped,
        calls_cleaned, dynamic_calls_cleaned,
    )

    result = {
        "_metadata": {
            "format": "superbol-cfg-preprocessed",
            "version": "1.0",
            "description": (
                "Preprocessed SuperBol CFG. 'performs' and 'gotos' are grouped "
                "by caller→callee with source line numbers. 'edges' array dropped "
                "(redundant with performs+gotos). Empty arrays omitted."
            ),
        },
        "statistics": stats,
        "nodes": node_index,
        "performs": performs_grouped,
        "gotos": gotos_grouped,
        "external_calls": calls_cleaned,
    }

    # Only include non-empty optional sections
    if dynamic_calls_cleaned:
        result["dynamic_calls"] = dynamic_calls_cleaned

    copybooks = raw.get("copybooks", [])
    if copybooks:
        result["copybooks"] = copybooks

    entry_points = raw.get("entry_points", [])
    if entry_points:
        result["entry_points"] = entry_points

    external_data = raw.get("external_data", [])
    if external_data:
        result["external_data"] = external_data

    file_sharing = raw.get("file_sharing", [])
    if file_sharing:
        result["file_sharing"] = file_sharing

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess SuperBol CFG metadata into compact format for the pipeline"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to raw SuperBol CFG JSON file",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="Output path (default: INPUT.preprocessed.json)",
    )
    args = parser.parse_args()

    input_path = args.input.resolve()
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        sys.exit(1)

    output_path = args.output
    if output_path is None:
        output_path = input_path.with_suffix(".preprocessed.json")
    else:
        output_path = output_path.resolve()

    # Read raw CFG
    print(f"Reading: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    input_size = input_path.stat().st_size
    print(f"  Raw size: {input_size:,} bytes")
    print(f"  Nodes: {len(raw.get('nodes', []))}")
    print(f"  Edges: {len(raw.get('edges', []))}")
    print(f"  Performs: {len(raw.get('performs', []))}")
    print(f"  Gotos: {len(raw.get('gotos', []))}")
    print(f"  Calls: {len(raw.get('calls', []))}")
    print(f"  Dynamic calls: {len(raw.get('dynamic_calls', []))}")

    # Preprocess
    result = preprocess_superbol_cfg(raw)

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    output_size = output_path.stat().st_size
    stats = result["statistics"]

    print(f"\nOutput: {output_path}")
    print(f"  Preprocessed size: {output_size:,} bytes ({output_size/input_size*100:.1f}% of original)")
    print(f"  Unique PERFORM relationships: {stats['unique_perform_relationships']}")
    print(f"  Total PERFORM statements: {stats['total_perform_statements']}")
    print(f"  Unique GO TO relationships: {stats['unique_goto_relationships']}")
    print(f"  Total GO TO statements: {stats['total_goto_statements']}")
    print(f"  External calls: {stats['external_calls']}")
    print(f"  Dynamic calls: {stats['dynamic_calls']}")


if __name__ == "__main__":
    main()
