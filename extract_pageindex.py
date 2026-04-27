#!/usr/bin/env python3
"""
Zero-LLM PageIndex extractor for structured code explanation documents.

Parses the markdown structure to build a hierarchical PageIndex tree
without any LLM calls. Extracts:
  - Per-block: **Purpose: Functional** as summary
  - Per-chunk: **Chunk Summary**, **Retrieval Tags**, **Retrieval Questions**
  - Doc-level: program name and source file from header

Expected document structure (contract):
  ## Hash-ID: {id} | Chunk {n}/{total} | Lines: {start}-{end}
  #### Block {n}: {title} (Lines {start}-{end})
  **Purpose:**
  - **Functional**: ...
  ### Chunk Summary for Chunk-ID: {id}
  **Summary:** ...
  ### Retrieval Tags for Chunk-ID: {id}
  **Tags:** ...
  ### Retrieval Questions for Chunk-ID: {id}
  1. ...

Usage:
    python demo/extract_pageindex.py INPUT.md [OUTPUT.json]
    python demo/extract_pageindex.py INPUT.md  # → INPUT.pageindex.json
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Regex patterns for document structure
# ---------------------------------------------------------------------------

# ## Hash-ID: 74aa6b041e31 | Chunk 1/1 | Lines: 1-256
RE_CHUNK_HEADER = re.compile(
    r"^## Hash-ID:\s*(\S+)\s*\|\s*Chunk\s+(\d+)/(\d+)\s*\|\s*Lines:\s*(\d+)-(\d+)",
    re.MULTILINE,
)

# #### Block 1: Using Directives and Namespace Declaration (Lines 1–4)
RE_BLOCK_HEADER = re.compile(
    r"^#### Block\s+(\d+):\s*(.+?)\s*\(Lines\s+(\d+)[–-](\d+)\)",
    re.MULTILINE,
)

# **Purpose:**
# - **Functional**: ...
RE_PURPOSE_FUNCTIONAL = re.compile(
    r"\*\*Purpose:\*\*\s*\n-\s*\*\*Functional\*\*:\s*(.+?)(?:\n-\s*\*\*|\n\n|\n\*\*)",
    re.DOTALL,
)

# Bold sub-section headers within a block:
#   **Purpose:**  **Technical Details:**  **Cross-References:**  etc.
# Matches "**SomeName:**" at start of line, captures everything until next bold header or end.
RE_BOLD_SECTION = re.compile(
    r"^\*\*(.+?):\*\*\s*\n(.*?)(?=^\*\*[A-Z].+?:\*\*|\n---|\Z)",
    re.MULTILINE | re.DOTALL,
)

# ### Chunk Summary for Chunk-ID: ...
# **Summary:** ...
RE_CHUNK_SUMMARY = re.compile(
    r"### Chunk Summary for Chunk-ID:\s*\S+\s*\n+\*\*Summary:\*\*\s*(.+?)(?:\n---|\n\n###|\Z)",
    re.DOTALL,
)

# ### Retrieval Tags for Chunk-ID: ...
# **Tags:** ...
RE_RETRIEVAL_TAGS = re.compile(
    r"### Retrieval Tags for Chunk-ID:\s*\S+\s*\n+\*\*Tags:\*\*\s*(.+?)(?:\n---|\n\n###|\Z)",
    re.DOTALL,
)

# ### Retrieval Questions for Chunk-ID: ...
RE_RETRIEVAL_QUESTIONS = re.compile(
    r"### Retrieval Questions for Chunk-ID:\s*\S+\s*\n+((?:\d+\..+\n?)+)",
    re.MULTILINE,
)

# Doc header: # ProgramName - Code Documentation
RE_DOC_HEADER = re.compile(r"^# (.+?)\s*-\s*Code Documentation", re.MULTILINE)

# **Source**: `path/to/file.cs`
RE_SOURCE_FILE = re.compile(r"\*\*Source\*\*:\s*`(.+?)`")

# Noise headers to skip (not useful for retrieval)
NOISE_HEADERS = {
    "Detailed Code-Block Explanation",
    "C# Code (Complete Verbatim Copy)",
    "COBOL Code (Complete Verbatim Copy)",
    "Source Code (Complete Verbatim Copy)",
    "Explanation by Block",
    "Chunk Completion Checklist",
}


# ---------------------------------------------------------------------------
# Extraction functions
# ---------------------------------------------------------------------------


def extract_doc_metadata(content: str) -> dict:
    """Extract program name and source file from doc header."""
    result = {}
    m = RE_DOC_HEADER.search(content)
    if m:
        result["program_name"] = m.group(1).strip()
    m = RE_SOURCE_FILE.search(content)
    if m:
        result["source_file"] = m.group(1).strip()
    return result


def extract_purpose_functional(text: str) -> str:
    """Extract the Functional line from a Purpose block."""
    m = RE_PURPOSE_FUNCTIONAL.search(text)
    if m:
        return m.group(1).strip()
    return ""


def extract_block_sections(block_text: str) -> dict:
    """Extract all bold sub-sections from a block into structured fields.

    Parses **Purpose:**, **Technical Details:**, **Cross-References:**,
    **Call Flow:**, **Data Flow:**, etc. into a dict keyed by snake_case name.
    """
    sections = {}
    for m in RE_BOLD_SECTION.finditer(block_text):
        header = m.group(1).strip()
        body = m.group(2).strip()
        if not body:
            continue

        # Convert header to snake_case key: "Technical Details" → "technical_details"
        key = header.lower().replace("-", " ").replace(" ", "_")

        if header == "Purpose":
            # Parse sub-bullets: - **Functional**: ..., - **Business Logic**: ..., etc.
            purpose = {}
            for line in body.split("\n"):
                line = line.strip()
                pm = re.match(r"-\s*\*\*(.+?)\*\*:\s*(.+)", line)
                if pm:
                    sub_key = pm.group(1).lower().replace(" ", "_")
                    purpose[sub_key] = pm.group(2).strip()
            sections["purpose"] = purpose

        elif header == "Technical Details":
            # Parse "- Key: value" lines into dict
            details = {}
            for line in body.split("\n"):
                line = line.strip()
                dm = re.match(r"-\s*(.+?):\s*(.+)", line)
                if dm:
                    sub_key = dm.group(1).strip().lower().replace("/", "_").replace(" ", "_")
                    details[sub_key] = dm.group(2).strip()
            sections["technical_details"] = details

        elif header == "Cross-References":
            # Parse "- Key: value" lines
            xrefs = {}
            for line in body.split("\n"):
                line = line.strip()
                xm = re.match(r"-\s*(.+?):\s*(.+)", line)
                if xm:
                    sub_key = xm.group(1).strip().lower().replace(" ", "_")
                    xrefs[sub_key] = xm.group(2).strip()
            sections["cross_references"] = xrefs

        elif header in ("Call Flow", "Data Flow"):
            # Keep as list of lines (flow entries)
            lines = [line.strip().lstrip("- ") for line in body.split("\n") if line.strip()]
            sections[key] = lines

        elif header == "Detailed Line-by-line Explanation":
            # Skip — too verbose for the tree, available in full text
            continue

        else:
            # Generic: store as raw string
            sections[key] = body

    return sections


def extract_chunk_metadata(chunk_text: str) -> dict:
    """Extract summary, tags, and retrieval questions from chunk footer."""
    result = {}

    m = RE_CHUNK_SUMMARY.search(chunk_text)
    if m:
        result["summary"] = m.group(1).strip()

    m = RE_RETRIEVAL_TAGS.search(chunk_text)
    if m:
        tags_str = m.group(1).strip()
        result["tags"] = [t.strip() for t in tags_str.split(",") if t.strip()]

    m = RE_RETRIEVAL_QUESTIONS.search(chunk_text)
    if m:
        questions_text = m.group(1).strip()
        result["retrieval_questions"] = [
            re.sub(r"^\d+\.\s*", "", q.strip())
            for q in questions_text.split("\n")
            if q.strip()
        ]

    return result


def split_into_chunks(content: str) -> list[tuple[str, str, int, int, int, int]]:
    """Split doc into chunks based on ## Hash-ID headers.

    Returns list of (hash_id, chunk_text, chunk_num, total_chunks, start_line, end_line).
    """
    matches = list(RE_CHUNK_HEADER.finditer(content))
    if not matches:
        return []

    chunks = []
    for i, m in enumerate(matches):
        hash_id = m.group(1)
        chunk_num = int(m.group(2))
        total_chunks = int(m.group(3))
        start_line = int(m.group(4))
        end_line = int(m.group(5))

        chunk_start = m.start()
        chunk_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        chunk_text = content[chunk_start:chunk_end]

        chunks.append((hash_id, chunk_text, chunk_num, total_chunks, start_line, end_line))

    return chunks


def extract_blocks_from_chunk(chunk_text: str) -> list[dict]:
    """Extract all #### Block nodes from a chunk's text."""
    matches = list(RE_BLOCK_HEADER.finditer(chunk_text))
    if not matches:
        return []

    blocks = []
    for i, m in enumerate(matches):
        block_num = int(m.group(1))
        title = m.group(2).strip()
        start_line = int(m.group(3))
        end_line = int(m.group(4))

        block_start = m.start()
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(chunk_text)
        block_text = chunk_text[block_start:block_end].strip()

        # Extract all bold sub-sections as structured fields
        sections = extract_block_sections(block_text)

        # Use Purpose.Functional as the primary summary for navigation
        purpose = sections.get("purpose", {})
        summary = purpose.get("functional", extract_purpose_functional(block_text))

        block = {
            "title": f"Block {block_num}: {title} (Lines {start_line}-{end_line})",
            "node_id": None,  # assigned later
            "summary": summary,
            "text": block_text,
            "line_num": start_line,
        }

        # Add structured sub-sections (skip empty ones)
        if purpose:
            block["purpose"] = purpose
        if sections.get("technical_details"):
            block["technical_details"] = sections["technical_details"]
        if sections.get("cross_references"):
            block["cross_references"] = sections["cross_references"]
        if sections.get("call_flow"):
            block["call_flow"] = sections["call_flow"]
        if sections.get("data_flow"):
            block["data_flow"] = sections["data_flow"]

        blocks.append(block)

    return blocks


def build_tree(content: str) -> dict:
    """Build the full PageIndex tree from a code explanation document."""

    doc_meta = extract_doc_metadata(content)
    chunks = split_into_chunks(content)

    # Assign node IDs
    node_counter = 0
    tree_nodes = []

    for hash_id, chunk_text, chunk_num, total_chunks, start_line, end_line in chunks:
        # Chunk-level metadata
        chunk_meta = extract_chunk_metadata(chunk_text)

        chunk_node = {
            "title": f"Chunk {chunk_num}/{total_chunks} | Lines: {start_line}-{end_line}",
            "node_id": str(node_counter).zfill(4),
            "hash_id": hash_id,
            "summary": chunk_meta.get("summary", ""),
            "tags": chunk_meta.get("tags", []),
            "retrieval_questions": chunk_meta.get("retrieval_questions", []),
            "line_start": start_line,
            "line_end": end_line,
        }
        node_counter += 1

        # Extract blocks within this chunk
        blocks = extract_blocks_from_chunk(chunk_text)
        child_nodes = []
        for block in blocks:
            block["node_id"] = str(node_counter).zfill(4)
            child_nodes.append(block)
            node_counter += 1

        chunk_node["nodes"] = child_nodes
        tree_nodes.append(chunk_node)

    result = {
        "doc_name": doc_meta.get("program_name", Path("unknown").stem),
        "source_file": doc_meta.get("source_file", ""),
        "extraction_mode": "zero-llm",
        "structure": tree_nodes,
    }

    return result


def count_nodes(nodes: list) -> int:
    return sum(1 + count_nodes(n.get("nodes", [])) for n in nodes)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Zero-LLM PageIndex extractor — builds tree from structured code explanation"
    )
    parser.add_argument("input", type=Path, help="Path to code explanation markdown")
    parser.add_argument(
        "output", type=Path, nargs="?", default=None,
        help="Output JSON path (default: INPUT.pageindex.json)",
    )
    parser.add_argument(
        "--include-text", action="store_true", default=True,
        help="Include full block text in nodes (default: true)",
    )
    parser.add_argument(
        "--no-text", action="store_true",
        help="Exclude block text from nodes (summaries only)",
    )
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

    print(f"PageIndex extractor (zero-LLM)")
    print(f"{'='*60}")
    print(f"Input:  {input_path}")
    print(f"  Size: {input_path.stat().st_size:,} bytes")
    print()

    start = time.time()
    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read()

    result = build_tree(content)
    elapsed = time.time() - start

    # Optionally strip text
    if args.no_text:
        for chunk in result.get("structure", []):
            for block in chunk.get("nodes", []):
                block.pop("text", None)

    # Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    structure = result.get("structure", [])
    total_nodes = count_nodes(structure)
    blocks_with_summary = sum(
        1 for chunk in structure
        for block in chunk.get("nodes", [])
        if block.get("summary")
    )
    chunks_with_summary = sum(1 for c in structure if c.get("summary"))

    print(f"Output: {output_path}")
    print(f"  Size:           {output_path.stat().st_size:,} bytes")
    print(f"  Chunks:         {len(structure)}")
    print(f"  Total nodes:    {total_nodes}")
    print(f"  Block summaries: {blocks_with_summary} (from Purpose:Functional)")
    print(f"  Chunk summaries: {chunks_with_summary} (from Chunk Summary)")
    print(f"  Time:           {elapsed:.3f}s (zero LLM calls)")


if __name__ == "__main__":
    main()
