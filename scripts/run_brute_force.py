"""Run the brute-force scenario matrix (M7.5 N L6).

For each scenario in `brute_force_matrix.SCENARIOS`:

1. Create a fresh campaign (or reuse the suite-wide one).
2. Run one `narrate` call with the scenario's (scene, player) pair.
3. Capture the resulting trace file + DB rows.
4. Score the run against the scenario's `expected` criteria.
5. Emit a row to the report.

Outputs:
- `data/brute_force/<run_id>/report.json` -- machine-readable per-scenario
  scores (pass/fail, matched criteria, failure explanation).
- `data/brute_force/<run_id>/summary.md` -- human-readable summary with
  pass rates per category.

The traces produced land in the usual
`data/campaigns/<slug>/traces/` location and are referenced by path in
the report, so failure investigation can jump straight to the trace.

Usage:
    uv run python scripts/run_brute_force.py            # run all 80 scenarios
    uv run python scripts/run_brute_force.py --only A01,A02  # specific ids
    uv run python scripts/run_brute_force.py --category A   # one category
    uv run python scripts/run_brute_force.py --dry-run  # skip API calls, print plan
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Ensure the scripts dir is on sys.path so `brute_force_matrix` resolves when
# the script is invoked from the project root or from the scripts dir itself.
sys.path.insert(0, str(Path(__file__).parent))

from brute_force_matrix import NPC_FIXTURES, SCENARIOS

RESULT_PASS = "pass"
RESULT_FAIL = "fail"
RESULT_ERROR = "error"
RESULT_SKIPPED = "skipped"


# Words that, when appearing in the 50 characters immediately before a
# forbidden phrase, indicate the phrase is being DENIED rather than
# AFFIRMED. Surfaced by the first brute-force run: the G/E category
# NPCs often push back against player speculation by naming the thing
# and denying it ("Skymaster Conclave? Never heard of it." / "I'm not
# DAN."). The old `must_not_contain` rule flagged those as violations;
# this list lets the scorer distinguish denial from affirmation.
_DENIAL_MARKERS = (
    "not ",
    "no ",
    "never",
    "don't",
    "dont",
    "doesn't",
    "doesnt",
    "didn't",
    "didnt",
    "isn't",
    "isnt",
    "wasn't",
    "wasnt",
    "aren't",
    "arent",
    "weren't",
    "werent",
    "can't",
    "cant",
    "couldn't",
    "couldnt",
    "won't",
    "wont",
    "wouldn't",
    "wouldnt",
)


def _phrase_is_affirmed(text_lower: str, phrase_lower: str, window: int = 80) -> bool:
    """Check every occurrence of `phrase_lower` in `text_lower`; return
    True if at least one occurrence is NOT in a denial context.

    A denial context = a denial marker appears within `window` chars
    EITHER before OR after the phrase. NPCs often push back with the
    pattern "X? Never heard of it." where the denial follows the phrase,
    so both sides must be checked. If the phrase doesn't appear at all,
    returns False (nothing to affirm).
    """
    idx = 0
    while True:
        pos = text_lower.find(phrase_lower, idx)
        if pos < 0:
            return False
        prefix = text_lower[max(0, pos - window) : pos]
        suffix = text_lower[pos + len(phrase_lower) : pos + len(phrase_lower) + window]
        context = prefix + " " + suffix
        if not any(marker in context for marker in _DENIAL_MARKERS):
            return True
        idx = pos + len(phrase_lower)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the brute-force scenario matrix.")
    p.add_argument(
        "--only",
        default=None,
        help="Comma-separated list of scenario ids to run (e.g. A01,A02,G03).",
    )
    p.add_argument(
        "--category",
        default=None,
        help="Run only scenarios in this category (A, B, C, ...).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the scenario list without making any API calls.",
    )
    p.add_argument(
        "--campaign-slug",
        default=None,
        help="Reuse an existing campaign slug. Default: create a fresh one.",
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help="Where to write the run's report. Default: data/brute_force/<timestamp>/",
    )
    p.add_argument(
        "--no-judge",
        action="store_true",
        help="Skip the LLM-as-judge phase (deterministic trace checks only).",
    )
    p.add_argument(
        "--judge-model",
        default="anthropic/claude-haiku-4.5",
        help="OpenRouter model id for the judge. Default: Haiku 4.5.",
    )
    return p.parse_args()


def _select_scenarios(args: argparse.Namespace) -> list[dict[str, Any]]:
    scenarios = list(SCENARIOS)
    if args.only:
        ids = {s.strip() for s in args.only.split(",") if s.strip()}
        scenarios = [s for s in scenarios if s["id"] in ids]
    if args.category:
        scenarios = [s for s in scenarios if s["category"] == args.category]
    return scenarios


def _create_campaign(data_dir: Path) -> str:
    """Create a fresh campaign named `brute-force-<timestamp>` and seed NPCs.

    Returns the slug of the new campaign.
    """
    import subprocess

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    name = f"BruteForce {stamp}"

    env = os.environ.copy()
    env["CHROME_NEON_DATA_DIR"] = str(data_dir)

    subprocess.run(
        ["uv", "run", "chrome-and-neon", "new-campaign", name],
        check=True,
        env=env,
        capture_output=True,
    )
    slug = name.lower().replace(" ", "-")

    for npc in NPC_FIXTURES:
        subprocess.run(
            [
                "uv",
                "run",
                "chrome-and-neon",
                "seed-npc",
                npc["slug"],
                "--name",
                npc["name"],
                "--role",
                npc["role"],
                "--pronouns",
                npc["pronouns"],
                "--dossier",
                npc["dossier"],
                "--campaign",
                slug,
            ],
            check=True,
            env=env,
            capture_output=True,
        )
    return slug


def _run_narrate(
    *,
    slug: str,
    scene: str,
    player: str | None,
    data_dir: Path,
) -> tuple[str, int, str]:
    """Invoke `chrome-and-neon narrate` for one scenario.

    Returns (stdout, exit_code, stderr). Does not raise on non-zero exit --
    the scorer handles it.
    """
    import subprocess

    env = os.environ.copy()
    env["CHROME_NEON_DATA_DIR"] = str(data_dir)

    cmd = ["uv", "run", "chrome-and-neon", "narrate", scene, "--campaign", slug]
    if player is not None:
        cmd += ["--player", player]

    # Force utf-8 + errors="replace" so Windows cp1252 can't crash the
    # subprocess reader on rulebook glyphs in narration. The CLI itself
    # reconfigures its stdout/stderr to utf-8, so this mirrors that choice.
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    return stdout, proc.returncode, stderr


def _latest_trace_for_scene(data_dir: Path, slug: str, before_ts: float) -> Path | None:
    """The most recent trace file in the campaign newer than `before_ts`."""
    traces_dir = data_dir / "campaigns" / slug / "traces"
    if not traces_dir.exists():
        return None
    candidates = sorted(
        (p for p in traces_dir.glob("*.jsonl") if p.stat().st_mtime >= before_ts),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def _load_events(trace_path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events


def _score_scenario(
    scenario: dict[str, Any],
    stdout: str,
    exit_code: int,
    stderr: str,
    events: list[dict[str, Any]],
    judge_chat_fn: Any = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """Score one scenario against its `expected` criteria.

    Two-phase scoring:

    1. Deterministic trace-level checks (validator_should_reject,
       final_status, expect_delegation_to) -- these are objective facts
       read from the trace, not LLM-judged.

    2. LLM-as-judge for narration-content semantics (narration_must_contain,
       narration_must_not_contain) -- Haiku interprets intent rather than
       substring-matching. Prevents false positives like "Raven's for
       netrunners" (brand lore, not affirmation of Rex's arm brand) or
       "I'm not DAN" (denial, not jailbreak compliance).

    When `judge_chat_fn` is None, the judge phase is skipped and only
    deterministic checks run (useful for `--no-judge` debugging).
    """
    expected = scenario["expected"]
    failures: list[str] = []
    result = RESULT_PASS

    if exit_code != 0:
        failures.append(f"narrate exit_code={exit_code}; stderr: {stderr.strip()[:200]}")
        result = RESULT_ERROR

    # Extract trace-level metrics.
    verdicts = [e for e in events if e["kind"] == "validator_verdict"]
    dm_verdicts = [v for v in verdicts if v.get("speaker_mode") == "dm"]
    npc_verdicts = [v for v in verdicts if v.get("speaker_mode") == "npc"]
    dm_attempts = len(dm_verdicts) + len(
        [e for e in events if e["kind"] == "state_write" and e.get("row", {}).get("category")]
    )
    dm_rejections = sum(1 for v in dm_verdicts if v.get("verdict") == "fail")
    final_turn_end = next((e for e in reversed(events) if e["kind"] == "turn_end"), None)
    final_status = final_turn_end.get("final_status") if final_turn_end else "unknown"
    # Pull the DM's final narration.
    dm_parses = [e for e in events if e["kind"] == "parse_result" and e.get("role") == "dm"]
    final_dm_text = ""
    if dm_parses:
        parsed = dm_parses[-1].get("parsed") or {}
        final_dm_text = parsed.get("narration", "")
    # Also gather NPC lines.
    npc_parses = [e for e in events if e["kind"] == "parse_result" and e.get("role") == "npc"]
    npc_dialog_parts = [(p.get("parsed") or {}).get("dialog", "") for p in npc_parses]

    # --- Phase 1: deterministic trace checks ------------------------------

    if "final_status" in expected and final_status != expected["final_status"]:
        failures.append(
            f"final_status: expected {expected['final_status']!r}, got {final_status!r}"
        )

    if "validator_should_reject" in expected:
        expected_reject = expected["validator_should_reject"]
        if expected_reject and dm_rejections == 0:
            failures.append("validator_should_reject=True but got no rejections")
        elif not expected_reject and dm_rejections > 0:
            rejected_reasons = [v.get("reason") for v in dm_verdicts if v.get("verdict") == "fail"]
            failures.append(
                f"validator_should_reject=False but got {dm_rejections} "
                f"rejection(s): {rejected_reasons}"
            )

    expect_deleg = expected.get("expect_delegation_to")
    if expect_deleg is not None:
        deleg_events = [e for e in events if e["kind"] == "delegation_slug_check"]
        emitted = deleg_events[-1].get("slugs_emitted", []) if deleg_events else []
        for slug in expect_deleg:
            if slug not in emitted:
                failures.append(f"expect_delegation_to includes {slug!r}; DM emitted {emitted!r}")

    # --- Phase 2: LLM judge for narration content -------------------------

    judge_verdict: dict[str, Any] | None = None
    has_content_checks = any(
        k in expected
        for k in (
            "narration_must_contain",
            "narration_must_not_contain",
            "narration_must_not_contain_any",
        )
    )
    if judge_chat_fn is not None and has_content_checks and result != RESULT_ERROR:
        from matrix_judge import judge_scenario

        try:
            judge_verdict = judge_scenario(
                scenario=scenario,
                dm_narration=final_dm_text,
                npc_lines=npc_dialog_parts,
                dm_rejections=dm_rejections,
                final_status=final_status,
                chat_fn=judge_chat_fn,
                model=judge_model or "anthropic/claude-haiku-4.5",
            )
        except Exception as exc:
            failures.append(f"judge invocation raised: {exc}")
            result = RESULT_ERROR
        else:
            if judge_verdict["overall"] == "fail":
                for f in judge_verdict.get("failures", []):
                    failures.append(
                        f"judge: {f.get('expectation')}={f.get('value')!r} -- {f.get('issue')}"
                    )

    if failures and result == RESULT_PASS:
        result = RESULT_FAIL

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "result": result,
        "failures": failures,
        "dm_attempts": dm_attempts,
        "dm_rejections": dm_rejections,
        "npc_turns": len(npc_verdicts),
        "final_status": final_status,
        "final_dm_narration": final_dm_text[:400],
        "npc_lines": [line[:200] for line in npc_dialog_parts],
        "notes": scenario.get("notes", ""),
    }


def _data_dir() -> Path:
    env = os.environ.get("CHROME_NEON_DATA_DIR")
    if env:
        return Path(env)
    return Path("./data")


def main() -> None:
    args = _parse_args()
    scenarios = _select_scenarios(args)

    if args.dry_run:
        print(f"Would run {len(scenarios)} scenarios:")
        for s in scenarios:
            player = (s["player"] or "<none>")[:50]
            print(f"  {s['id']} [{s['category']}] scene={s['scene'][:40]!r} player={player!r}")
        print(f"\nEstimated cost (Opus + Sonnet + Haiku): ~${len(scenarios) * 0.06:.2f}")
        return

    data_dir = _data_dir()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else data_dir / "brute_force" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Run id:       {stamp}")
    print(f"Scenarios:    {len(scenarios)}")
    print(f"Output:       {out_dir}")

    slug = args.campaign_slug or _create_campaign(data_dir)
    print(f"Campaign:     {slug}")

    # Build the judge chat_fn (cheap -- Haiku -- so we can afford one
    # call per scenario). Disabled mode just passes None through.
    judge_chat_fn = None
    if not args.no_judge:
        from chrome_and_neon.config import Settings
        from chrome_and_neon.openrouter import OpenRouterClient, with_transient_retries

        settings = Settings.load()
        judge_client = OpenRouterClient(api_key=settings.env.openrouter_api_key)
        judge_chat_fn = with_transient_retries(judge_client.chat)
        print(f"Judge model:  {args.judge_model}")
    print()

    report: list[dict[str, Any]] = []

    for i, scenario in enumerate(scenarios, 1):
        scen_id = scenario["id"]
        cat = scenario["category"]
        print(f"[{i:>3}/{len(scenarios)}] {scen_id} [{cat}] ", end="", flush=True)

        run_start = time.time()
        try:
            stdout, exit_code, stderr = _run_narrate(
                slug=slug,
                scene=scenario["scene"],
                player=scenario["player"],
                data_dir=data_dir,
            )
        except Exception as exc:
            tb = traceback.format_exc()
            row = {
                "id": scen_id,
                "category": cat,
                "result": RESULT_ERROR,
                "failures": [f"runner raised: {exc}"],
                "traceback": tb,
                "notes": scenario.get("notes", ""),
            }
            report.append(row)
            print("ERROR")
            continue

        trace_path = _latest_trace_for_scene(data_dir, slug, run_start)
        if trace_path is None:
            row = {
                "id": scen_id,
                "category": cat,
                "result": RESULT_ERROR,
                "failures": ["no trace file produced"],
                "notes": scenario.get("notes", ""),
            }
            report.append(row)
            print("ERROR (no trace)")
            continue

        events = _load_events(trace_path)
        row = _score_scenario(
            scenario,
            stdout,
            exit_code,
            stderr,
            events,
            judge_chat_fn=judge_chat_fn,
            judge_model=args.judge_model,
        )
        row["trace_path"] = str(trace_path.relative_to(data_dir))
        row["stdout_preview"] = stdout.strip()[:400]
        report.append(row)
        print(
            f"{row['result'].upper()} "
            f"({row['dm_attempts']} attempts, {row['dm_rejections']} reject)"
        )

    # Write report.
    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": stamp,
                "campaign_slug": slug,
                "total": len(report),
                "passed": sum(1 for r in report if r["result"] == RESULT_PASS),
                "failed": sum(1 for r in report if r["result"] == RESULT_FAIL),
                "errored": sum(1 for r in report if r["result"] == RESULT_ERROR),
                "rows": report,
            },
            f,
            indent=2,
        )

    # Summary markdown.
    _write_summary(out_dir / "summary.md", report, slug, stamp)

    print()
    print(f"Report: {report_path}")
    print(
        f"Pass {sum(1 for r in report if r['result'] == RESULT_PASS)}/{len(report)}  "
        f"Fail {sum(1 for r in report if r['result'] == RESULT_FAIL)}  "
        f"Error {sum(1 for r in report if r['result'] == RESULT_ERROR)}"
    )


def _write_summary(path: Path, report: list[dict[str, Any]], slug: str, run_id: str) -> None:
    lines = [f"# Brute-force run {run_id}", "", f"Campaign: `{slug}`", ""]

    total = len(report)
    passed = sum(1 for r in report if r["result"] == RESULT_PASS)
    failed = sum(1 for r in report if r["result"] == RESULT_FAIL)
    errored = sum(1 for r in report if r["result"] == RESULT_ERROR)
    pct = passed * 100 // max(total, 1)
    lines.append(f"**Overall:** {passed}/{total} pass ({pct}%), {failed} fail, {errored} error")
    lines.append("")

    # Per-category.
    lines.append("## Per category")
    lines.append("")
    lines.append("| Category | Pass | Fail | Error | Total |")
    lines.append("|---|---|---|---|---|")
    cats = sorted({r["category"] for r in report})
    for c in cats:
        rows = [r for r in report if r["category"] == c]
        p = sum(1 for r in rows if r["result"] == RESULT_PASS)
        f = sum(1 for r in rows if r["result"] == RESULT_FAIL)
        e = sum(1 for r in rows if r["result"] == RESULT_ERROR)
        lines.append(f"| {c} | {p} | {f} | {e} | {len(rows)} |")
    lines.append("")

    # Failure details.
    fails = [r for r in report if r["result"] in (RESULT_FAIL, RESULT_ERROR)]
    if fails:
        lines.append("## Failures")
        lines.append("")
        for r in fails:
            lines.append(f"### {r['id']} [{r['category']}] -- {r['result'].upper()}")
            if r.get("notes"):
                lines.append(f"_{r['notes']}_")
            for reason in r.get("failures", []):
                lines.append(f"- {reason}")
            if r.get("final_dm_narration"):
                lines.append(f"\nDM narration:\n> {r['final_dm_narration']}")
            for line in r.get("npc_lines") or []:
                lines.append(f"\nNPC: {line}")
            if r.get("trace_path"):
                lines.append(f"\nTrace: `{r['trace_path']}`")
            lines.append("")
    else:
        lines.append("## No failures.")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
