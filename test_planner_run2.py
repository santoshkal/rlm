"""Standalone driver: run the error-handling planner against real metadata
and real Claude. No pipeline scaffolding — just the planner under test."""

import asyncio
import json
import sys
import time
from pathlib import Path

# Make sure we import the rlm package from demo/, not the parent rlm/ project
sys.path.insert(0, str(Path(__file__).parent))

from pipeline import call_claude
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
    pageindex_path = Path(
        "output-27-04-y-comb/IScriptCommand-documentation-08-04-2026.pageindex.json"
    )
    with open(pageindex_path) as f:
        page_index = json.load(f)

    metadata = {"page_index": page_index}

    t0 = time.time()
    output, stats = await run_planner(
        section_id="error-handling",
        metadata=metadata,
        llm_fn=planner_llm,
        program_name="IScriptCommand",
    )
    elapsed = time.time() - t0

    out_dir = Path("output-baseline")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "error-handling_planner_run2.md"
    out_path.write_text(output)

    print(f"\n{'=' * 60}")
    print(f"Stats: {stats}")
    print(f"Wall clock: {elapsed:.1f}s")
    print(f"Output: {out_path} ({len(output):,} chars)")
    print(f"{'=' * 60}\n")
    print(output[:2000])
    if len(output) > 2000:
        print(f"\n... [{len(output) - 2000} more chars] ...")


if __name__ == "__main__":
    asyncio.run(main())
