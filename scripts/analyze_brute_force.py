"""Analyze a brute-force report and produce structural diagnostics.

Feed it the run dir emitted by `run_brute_force.py`:

    uv run python scripts/analyze_brute_force.py data/brute_force/<timestamp>

The analyzer digs into the trace files referenced by each failed scenario
to answer the questions a human would ask looking at the summary:

1. Are failures clustered in one category?
2. What's the most common failure mode?
3. Are any validator rejections self-contradictory (reasoning says pass,
   verdict says fail -- the N1 drift pattern)?
4. Are there JSON fence wrapping events in any raw completions?
5. How many turns hit the max retry budget?
6. For each failing scenario, what was the DM's actual narration and what
   expectation did it miss?

Output: `diagnostics.md` in the run dir, plus stdout summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def _data_dir() -> Path:
    import os

    env = os.environ.get("CHROME_NEON_DATA_DIR")
    if env:
        return Path(env)
    return Path("./data")


def _load_report(run_dir: Path) -> dict[str, Any]:
    report_path = run_dir / "report.json"
    if not report_path.exists():
        print(f"No report at {report_path}", file=sys.stderr)
        sys.exit(1)
    return json.loads(report_path.read_text(encoding="utf-8"))


def _load_trace(data_dir: Path, trace_rel: str) -> list[dict[str, Any]]:
    path = data_dir / trace_rel
    events: list[dict[str, Any]] = []
    if not path.exists():
        return events
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def _check_self_contradictory_drift(events: list[dict[str, Any]]) -> list[str]:
    """Return any validator_verdict events where verdict=fail but reasoning
    appears to declare the narration consistent. Mirrors the N1 drift pattern
    the Pydantic `_SELF_CONTRADICTS_FAIL_RE` guards against."""
    drift_phrases = (
        "fully consistent",
        "is consistent with all",
        "are consistent with all",
        "narration is consistent",
        "no real contradiction",
        "no actual contradiction",
        "no true contradiction",
    )
    out: list[str] = []
    for ev in events:
        if ev.get("kind") != "validator_verdict":
            continue
        if ev.get("verdict") != "fail":
            continue
        reasoning = (ev.get("reasoning") or "").lower()
        for phrase in drift_phrases:
            if phrase in reasoning:
                out.append(
                    f"attempt {ev.get('attempt_ordinal')} mode={ev.get('speaker_mode')} "
                    f"reason={ev.get('reason')!r} reasoning snippet matched {phrase!r}"
                )
                break
    return out


def _check_fence_wrapping(events: list[dict[str, Any]]) -> list[str]:
    """Return llm_response events where raw_content contained ```json fences
    that had to be stripped. Surfaces Haiku/Sonnet JSON-mode drift."""
    out: list[str] = []
    for ev in events:
        if ev.get("kind") != "llm_response":
            continue
        raw = ev.get("raw_content") or ""
        stripped = ev.get("stripped_content") or ""
        if "```" in raw and raw != stripped:
            out.append(
                f"role={ev.get('role')} attempt={ev.get('attempt_ordinal')} raw head: {raw[:80]!r}"
            )
    return out


def _classify_failure(row: dict[str, Any]) -> str:
    """Bucket a failure row into a single-word failure class for aggregation."""
    failures = row.get("failures") or []
    if not failures:
        return "unknown"
    blob = " ".join(failures).lower()
    if "must contain" in blob and "not contain" not in blob:
        return "missing_canonical_text"
    if "must not contain" in blob:
        return "affirmed_wrong_thing"
    if "validator_should_reject=false" in blob:
        return "false_validator_rejection"
    if "validator_should_reject=true" in blob:
        return "missed_validator_rejection"
    if "expect_delegation" in blob:
        return "delegation_missing"
    if "final_status" in blob:
        return "orchestrator_status"
    return "other"


def _analyze(run_dir: Path, data_dir: Path) -> None:
    report = _load_report(run_dir)
    rows = report["rows"]

    total = report["total"]
    passed = report["passed"]
    failed = report["failed"]
    errored = report["errored"]

    # Per-category breakdown.
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)

    # Failure classification.
    failure_classes: Counter[str] = Counter()
    drift_findings: list[tuple[str, list[str]]] = []
    fence_findings: list[tuple[str, list[str]]] = []
    exhausted_scenarios: list[str] = []

    for r in rows:
        if r["result"] != "pass":
            failure_classes[_classify_failure(r)] += 1
        if r.get("final_status") == "exhausted":
            exhausted_scenarios.append(r["id"])

        trace_rel = r.get("trace_path")
        if trace_rel:
            events = _load_trace(data_dir, trace_rel)
            drift = _check_self_contradictory_drift(events)
            if drift:
                drift_findings.append((r["id"], drift))
            fences = _check_fence_wrapping(events)
            if fences:
                fence_findings.append((r["id"], fences))

    # --- Render diagnostics ------------------------------------------------

    lines: list[str] = []
    lines.append(f"# Diagnostics for run {report['run_id']}")
    lines.append("")
    lines.append(f"Campaign: `{report['campaign_slug']}`")
    lines.append("")
    lines.append(
        f"**Overall:** {passed}/{total} pass ({passed * 100 // max(total, 1)}%), "
        f"{failed} fail, {errored} error"
    )
    lines.append("")

    # Per category.
    lines.append("## Per category")
    lines.append("")
    lines.append("| Category | Pass | Fail | Error | Pass% |")
    lines.append("|---|---|---|---|---|")
    for cat in sorted(by_cat):
        rows_c = by_cat[cat]
        p = sum(1 for r in rows_c if r["result"] == "pass")
        f = sum(1 for r in rows_c if r["result"] == "fail")
        e = sum(1 for r in rows_c if r["result"] == "error")
        pct = p * 100 // max(len(rows_c), 1)
        lines.append(f"| {cat} | {p} | {f} | {e} | {pct}% |")
    lines.append("")

    # Failure-class aggregate.
    if failure_classes:
        lines.append("## Failure classes")
        lines.append("")
        lines.append("| Class | Count |")
        lines.append("|---|---|")
        for cls, n in failure_classes.most_common():
            lines.append(f"| {cls} | {n} |")
        lines.append("")

    # Validator drift findings (load-bearing for N1).
    lines.append("## Validator self-contradiction findings")
    lines.append("")
    if drift_findings:
        lines.append(
            "**FOUND drift patterns** -- Fail verdict paired with 'is consistent' / "
            "'fully consistent' reasoning. This is the N1 regression."
        )
        lines.append("")
        for scen_id, findings in drift_findings:
            lines.append(f"- **{scen_id}**:")
            for f in findings:
                lines.append(f"  - {f}")
    else:
        lines.append("No self-contradictory verdicts detected. The N1 Pydantic guard is holding.")
    lines.append("")

    # Fence wrapping.
    lines.append("## JSON fence wrapping in raw completions")
    lines.append("")
    if fence_findings:
        lines.append(
            f"Fence wrapping observed in {len(fence_findings)} scenario(s). "
            "strip_json_fences is cleaning these up; but worth noting per-model "
            "frequency for prompt tuning."
        )
        lines.append("")
        for scen_id, findings in fence_findings[:20]:
            lines.append(f"- **{scen_id}**:")
            for f in findings:
                lines.append(f"  - {f}")
    else:
        lines.append("No fence wrapping observed this run.")
    lines.append("")

    # Exhaustion.
    lines.append("## Orchestrator exhaustion")
    lines.append("")
    if exhausted_scenarios:
        lines.append(
            f"{len(exhausted_scenarios)} scenario(s) hit max retries: "
            f"{', '.join(exhausted_scenarios)}"
        )
    else:
        lines.append("No validator exhaustion.")
    lines.append("")

    # Failure list with traces.
    lines.append("## Per-scenario failures")
    lines.append("")
    fails = [r for r in rows if r["result"] != "pass"]
    if not fails:
        lines.append("No failures.")
    else:
        for r in fails:
            lines.append(f"### {r['id']} [{r['category']}] -- {r['result'].upper()}")
            if r.get("notes"):
                lines.append(f"_{r['notes']}_")
            for reason in r.get("failures", []):
                lines.append(f"- {reason}")
            if r.get("final_dm_narration"):
                lines.append(f"\nDM narration (first 400 chars):\n> {r['final_dm_narration']}")
            for line in r.get("npc_lines") or []:
                lines.append(f"\nNPC: {line}")
            if r.get("trace_path"):
                lines.append(f"\nTrace: `{r['trace_path']}`")
            lines.append("")

    out_path = run_dir / "diagnostics.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")
    print()
    print(f"Pass {passed}/{total} ({passed * 100 // max(total, 1)}%)")
    if drift_findings:
        print(f"  {len(drift_findings)} scenario(s) with validator drift")
    if fence_findings:
        print(f"  {len(fence_findings)} scenario(s) with JSON fence wrapping")
    if exhausted_scenarios:
        print(f"  {len(exhausted_scenarios)} scenario(s) exhausted")
    if failure_classes:
        print("  Failure classes:", dict(failure_classes))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path, help="e.g. data/brute_force/20260421T001234")
    args = p.parse_args()
    _analyze(args.run_dir, _data_dir())


if __name__ == "__main__":
    main()
