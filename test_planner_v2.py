"""Validate the refactored single-chain planner against the error-handling
baseline. Hits real Claude. Saves output for diff."""

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import yaml

from pipeline import call_claude, get_section_instruction, get_section_template
from rlm import run_planner


async def planner_llm(prompt: str) -> str:
    text, _ = await call_claude(
        prompt,
        model="claude-opus-4-6",
        max_thinking_tokens=None,
        max_output_tokens=64000,
    )
    return text


async def main():
    # Load template
    with open("/home/santosh/cobol-work/agent/languages/dotnet/template.yaml") as f:
        template_data = yaml.safe_load(f)

    instruction = get_section_instruction(template_data, "error-handling")
    section_template = get_section_template(template_data, "error-handling")

    # Load real metadata
    pi = json.load(open("output-27-04-y-comb/IScriptCommand-documentation-08-04-2026.pageindex.json"))
    cr = json.load(open("/home/santosh/cobol-work/output-imes/metadata-5p/cross_references/per_file/ScriptEngine__IScriptCommand.cs.json"))
    metadata = {"page_index": pi, "cross_references": cr}

    t0 = time.time()
    out, stats = await run_planner(
        section_id="error-handling",
        section_title="Error Handling Strategy",
        instruction=instruction,
        template=section_template,
        metadata=metadata,
        llm_fn=planner_llm,
        program_name="IScriptCommand",
    )
    print(f"\n=== Stats ===\n{stats}\nelapsed: {time.time()-t0:.1f}s")
    out_path = Path("output-baseline/error-handling_planner_v2.md")
    out_path.write_text(out)
    print(f"Saved: {out_path} ({len(out):,} chars)\n")
    print(out[:1200])
    if len(out) > 1200:
        print(f"... [{len(out)-1200} more chars] ...")


if __name__ == "__main__":
    asyncio.run(main())
