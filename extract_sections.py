#!/usr/bin/env python3
"""
Extract sections from detailed-code-explanation.md into separate files.

Walks through the document and extracts:
  - All **Purpose:** blocks → purpose.md
  - All **Detailed Line-by-line Explanation:**, **Technical Details:**,
    **Call Flow:**, **Data Flow:** blocks → technical-details.md

Each extracted block is prefixed with its parent block header
(e.g., "#### Block 1: COMPILER DIRECTIVES (Lines 1-2)") for context.

Usage:
    python demo/extract_sections.py [--input PATH] [--output-dir DIR]
"""

import argparse
import re
from pathlib import Path

# The bold-text section headings used in the document
PURPOSE_HEADING = "**Purpose:**"
TECHNICAL_HEADINGS = {
    "**Detailed Line-by-line Explanation:**",
    "**Technical Details:**",
    "**Call Flow:**",
    "**Data Flow:**",
}

# All known section headings (for determining where a section ends)
ALL_HEADINGS = {PURPOSE_HEADING} | TECHNICAL_HEADINGS

# Pattern matching block headers like "#### Block 1: NAME (Lines X-Y)"
BLOCK_HEADER_RE = re.compile(r"^#{3,4}\s+Block\s+\d+", re.MULTILINE)


def extract_sections(input_path: Path, output_dir: Path):
    text = input_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    purpose_parts: list[str] = []
    technical_parts: list[str] = []

    current_block_header: str | None = None
    current_section: str | None = None  # which heading we're inside
    current_lines: list[str] = []

    # Track which block headers have been written to each file
    purpose_block_written: set[str] = set()
    technical_block_written: set[str] = set()

    def flush_section():
        """Write accumulated lines to the appropriate output list."""
        nonlocal current_section, current_lines
        if current_section is None or not current_lines:
            current_lines = []
            return

        content = "".join(current_lines)
        block_prefix = f"{current_block_header}\n\n" if current_block_header else ""

        if current_section == PURPOSE_HEADING:
            if current_block_header and current_block_header not in purpose_block_written:
                purpose_parts.append(block_prefix)
                purpose_block_written.add(current_block_header)
            purpose_parts.append(content)
            purpose_parts.append("\n")
        elif current_section in TECHNICAL_HEADINGS:
            if current_block_header and current_block_header not in technical_block_written:
                technical_parts.append(block_prefix)
                technical_block_written.add(current_block_header)
            technical_parts.append(content)
            technical_parts.append("\n")

        current_lines = []

    for line in lines:
        stripped = line.strip()

        # Check for block header (#### Block N: ...)
        if BLOCK_HEADER_RE.match(stripped):
            flush_section()
            current_section = None
            current_block_header = stripped
            continue

        # Check if this line starts a known section heading
        matched_heading = None
        for heading in ALL_HEADINGS:
            if stripped.startswith(heading):
                matched_heading = heading
                break

        if matched_heading is not None:
            flush_section()
            current_section = matched_heading
            current_lines.append(line)
            continue

        # Horizontal rule (---) or chunk-level headers end the current section
        if stripped == "---" or re.match(r"^#{2,3}\s", stripped):
            flush_section()
            current_section = None
            continue

        # If we're inside a tracked section, accumulate the line
        if current_section is not None:
            current_lines.append(line)

    # Flush any remaining section
    flush_section()

    # Write output files
    output_dir.mkdir(parents=True, exist_ok=True)

    purpose_path = output_dir / "purpose.md"
    purpose_path.write_text(
        f"# Purpose Sections\n\n"
        f"Extracted from: {input_path.name}\n\n---\n\n"
        + "".join(purpose_parts),
        encoding="utf-8",
    )

    technical_path = output_dir / "technical-details.md"
    technical_path.write_text(
        f"# Technical Details\n\n"
        f"Extracted from: {input_path.name}\n"
        f"Sections: Detailed Line-by-line Explanation, Technical Details, "
        f"Call Flow, Data Flow\n\n---\n\n"
        + "".join(technical_parts),
        encoding="utf-8",
    )

    # Print summary
    purpose_count = sum(1 for p in purpose_parts if p.startswith(PURPOSE_HEADING))
    technical_heading_count = sum(
        1 for p in technical_parts
        if any(p.startswith(h) for h in TECHNICAL_HEADINGS)
    )

    print(f"Input:  {input_path} ({len(lines):,} lines)")
    print(f"Output: {purpose_path} ({purpose_path.stat().st_size:,} bytes, {purpose_count} blocks)")
    print(f"Output: {technical_path} ({technical_path.stat().st_size:,} bytes, {technical_heading_count} sections)")


def main():
    parser = argparse.ArgumentParser(
        description="Extract Purpose and Technical sections from code explanation"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "detailed-code-explanation.md",
        help="Path to detailed-code-explanation.md",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Output directory (default: demo/output/)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}")
        raise SystemExit(1)

    extract_sections(args.input, args.output_dir)


if __name__ == "__main__":
    main()
