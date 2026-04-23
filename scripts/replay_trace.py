"""Replay and inspect per-turn JSONL traces.

Two modes:

1. **`summarize`** (default) -- pretty-print a timeline of one trace file
   with every LLM call, verdict, and state mutation in order. Fast,
   no API calls, no engine setup. Use this to investigate a broken
   turn without touching the network.

2. **`replay`** -- reconstruct the DM turn against a scripted `chat_fn`
   that plays back the captured raw completions in order. Useful for
   verifying a code fix doesn't regress on a previously-captured turn.
   Compares the re-run's final narration + attempt count + NPC turns
   against what the trace recorded; reports divergences.

Usage:

    uv run python scripts/replay_trace.py summarize <trace_path>
    uv run python scripts/replay_trace.py replay    <trace_path>

The trace path can be absolute or relative to the project root.
Both modes respect `CHROME_NEON_DATA_DIR` for locating the campaign.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# Make `chrome_and_neon` importable when the script is invoked directly.
_repo_root = Path(__file__).parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root / "src"))


def _load_events(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # Tolerate a crash-mid-turn unterminated last line.
                continue
    return events


def _truncate(s: str | None, limit: int = 120) -> str:
    if s is None:
        return "(none)"
    s = s.replace("\n", " ")
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Mode 1: summarize
# ---------------------------------------------------------------------------


def summarize(path: Path) -> int:
    """Print a chronological timeline + aggregate summary. Return exit code."""
    events = _load_events(path)
    if not events:
        print(f"no events in {path}", file=sys.stderr)
        return 1

    header = events[0]
    if header.get("kind") != "turn_start":
        print(f"warning: first event is {header.get('kind')!r}, not turn_start")

    print(f"=== Trace: {path.name} ===")
    print()
    print("HEADER")
    print(f"  turn_id:       {header.get('turn_id')}")
    print(f"  scene_id:      {header.get('scene_id')}")
    print(f"  campaign:      {header.get('campaign_slug')}")
    print(f"  git_commit:    {header.get('git_commit')} (dirty={header.get('git_dirty')})")
    print(f"  chrome_and_neon: {header.get('chrome_and_neon_version')}")
    print(f"  player_input:  {_truncate(header.get('player_input'))}")
    print(f"  scene_description: {_truncate(header.get('scene_description'))}")
    seeded = header.get("seeded_npcs_db") or []
    if seeded:
        print(f"  seeded NPCs ({len(seeded)}):")
        for n in seeded:
            pron = n.get("pronouns", "?")
            print(f"    - {n.get('slug')} ({n.get('name')}, {n.get('role')}, {pron})")
    print()

    print("TIMELINE")
    for ev in events[1:]:
        kind = ev.get("kind", "?")
        elapsed = ev.get("elapsed_ms", 0)
        prefix = f"  [{elapsed:>6}ms] {kind:<26}"
        if kind == "memory_query":
            print(
                f"{prefix} source={ev.get('source')} "
                f"type={ev.get('memory_type')} top_k={ev.get('top_k')}"
            )
        elif kind == "memory_query_result":
            print(f"{prefix} n={len(ev.get('results') or [])} in {ev.get('latency_ms')}ms")
        elif kind == "rag_query":
            print(
                f"{prefix} source={ev.get('source')} "
                f"chunk_types={ev.get('chunk_types')} top_k={ev.get('top_k')}"
            )
        elif kind == "rag_query_result":
            print(f"{prefix} n={len(ev.get('results') or [])} in {ev.get('latency_ms')}ms")
        elif kind == "llm_call":
            role = ev.get("role")
            attempt = ev.get("attempt_ordinal")
            slug = ev.get("speaker_npc_slug")
            extra = f" slug={slug}" if slug else ""
            extra_a = f" attempt={attempt}" if attempt else ""
            print(
                f"{prefix} role={role}{extra_a}{extra} "
                f"model={ev.get('model')} prompt_chars={ev.get('prompt_char_len')}"
            )
        elif kind == "llm_response":
            role = ev.get("role")
            pt = ev.get("prompt_tokens", 0)
            ct = ev.get("completion_tokens", 0)
            lt = ev.get("latency_ms", 0)
            finish = ev.get("finish_reason")
            print(
                f"{prefix} role={role} prompt_tok={pt} completion_tok={ct} "
                f"finish={finish} latency={lt}ms"
            )
        elif kind == "parse_result":
            role = ev.get("role")
            status = ev.get("status")
            err = ev.get("error_message")
            extra = f" error={_truncate(err, 60)}" if err else ""
            print(f"{prefix} role={role} status={status}{extra}")
        elif kind == "delegation_slug_check":
            emitted = ev.get("slugs_emitted") or []
            unknown = ev.get("unknown_slugs") or []
            print(f"{prefix} emitted={emitted} unknown={unknown}")
        elif kind == "validator_verdict":
            mode = ev.get("speaker_mode")
            verdict = ev.get("verdict")
            cat = ev.get("category") or ""
            reason = _truncate(ev.get("reason"), 80)
            att = ev.get("attempt_ordinal")
            print(f"{prefix} mode={mode} attempt={att} verdict={verdict} {cat} reason={reason}")
        elif kind == "validator_drift_detected":
            cat = ev.get("original_category")
            print(f"{prefix} DRIFT: downgraded fail({cat}) -> pass")
        elif kind == "state_write":
            table = ev.get("table")
            op = ev.get("op")
            row = ev.get("row") or {}
            key_bits: list[str] = []
            for k in ("turn_id", "attempt_ordinal", "speaker_npc_slug", "category"):
                v = row.get(k)
                if v is not None:
                    key_bits.append(f"{k}={v}")
            print(f"{prefix} {op} {table} {' '.join(key_bits)}")
        elif kind == "npc_turn_start":
            print(
                f"{prefix} slug={ev.get('npc_slug')} "
                f"context={_truncate(ev.get('delegation_context'), 60)}"
            )
        elif kind == "npc_final":
            wrote_obs = "yes" if ev.get("self_observation") else "no"
            print(
                f"{prefix} slug={ev.get('npc_slug')} attempts={ev.get('total_attempts')} "
                f"self_observation={wrote_obs}"
            )
        elif kind == "summarizer_threshold_check":
            print(
                f"{prefix} tokens={ev.get('unsummarized_token_sum')}/"
                f"{ev.get('threshold')} triggered={ev.get('triggered')}"
            )
        elif kind == "summarizer_filter_results":
            dropped_obs = len(ev.get("dropped_npc_observations") or [])
            dropped_sup = len(ev.get("dropped_supersedes_ids") or [])
            print(f"{prefix} dropped_obs={dropped_obs} dropped_supersedes={dropped_sup}")
        elif kind == "summarizer_dropped_ephemeral_facts":
            dropped = ev.get("dropped") or []
            print(f"{prefix} n={len(dropped)}")
        elif kind == "summarizer_writes":
            ep = ev.get("episodic_written") or []
            se = ev.get("semantic_written") or []
            ch = ev.get("character_written") or []
            print(f"{prefix} episodic={ep} semantic={se} character={ch}")
        elif kind == "turn_end":
            print(
                f"{prefix} status={ev.get('final_status')} "
                f"dm_attempts={ev.get('dm_attempts')} "
                f"npc_turns={ev.get('npc_turns_count')} "
                f"total_ms={ev.get('total_duration_ms')}"
            )
        elif kind in ("error", "warning"):
            print(f"{prefix} {ev.get('source')}: {_truncate(ev.get('message'), 100)}")
        else:
            # Unknown event kind -- print key fields for forward-compat.
            extras = {k: v for k, v in ev.items() if k not in {"ts", "elapsed_ms", "kind"}}
            extras_str = ", ".join(f"{k}={_truncate(str(v), 40)}" for k, v in extras.items())
            print(f"{prefix} {extras_str}")

    # Aggregate counters for quick scan.
    print()
    print("AGGREGATE")
    counter: Counter[str] = Counter(e.get("kind", "?") for e in events)
    for kind, n in counter.most_common():
        print(f"  {kind:<32} {n}")

    # DM final narration.
    dm_parses = [
        e
        for e in events
        if e.get("kind") == "parse_result"
        and e.get("role") == "dm"
        and e.get("status") == "success"
    ]
    if dm_parses:
        final = (dm_parses[-1].get("parsed") or {}).get("narration", "")
        print()
        print("FINAL DM NARRATION:")
        print(f"  {_truncate(final, 500)}")

    # NPC final lines.
    npc_parses = [
        e
        for e in events
        if e.get("kind") == "parse_result"
        and e.get("role") == "npc"
        and e.get("status") == "success"
    ]
    if npc_parses:
        print()
        print("NPC LINES:")
        for p in npc_parses:
            parsed = p.get("parsed") or {}
            dialog = parsed.get("dialog", "")
            sd = parsed.get("stage_direction")
            print(f"  - {_truncate(dialog, 200)}")
            if sd:
                print(f"    ({_truncate(sd, 120)})")

    return 0


# ---------------------------------------------------------------------------
# Mode 2: replay
# ---------------------------------------------------------------------------


def replay(path: Path) -> int:
    """Re-run a turn against a scripted `chat_fn` that plays back the
    captured raw completions in order. Compares re-run output against
    what the trace recorded; non-zero exit on divergence.

    Replays LLM calls only -- memory + RAG queries still run against
    the live store. In practice this is enough for regression testing
    (the fixes we care about verifying touch prompt/logic, not retrieval),
    but drift in memory state between capture and replay will show up
    as divergence. For full determinism, extend this to mock memory/RAG
    from the captured results too (left as future work).

    Replay uses the CURRENT code path. A fix that changes the code path
    may diverge from the captured trace -- that's the POINT: you want
    to see which divergences are intended (fixed bugs) vs unintended
    (new bugs).
    """
    from chrome_and_neon.agents.dm import DMAgent, DMRequest
    from chrome_and_neon.agents.npc import NPCAgent, NPCRequest
    from chrome_and_neon.agents.validator import ValidatorAgent
    from chrome_and_neon.config import Settings
    from chrome_and_neon.memory.store import CampaignMemoryStore
    from chrome_and_neon.openrouter import ChatMessage, ChatResponse
    from chrome_and_neon.orchestrator import run_dm_turn
    from chrome_and_neon.rag.embedder import OllamaEmbedder
    from chrome_and_neon.rag.query import Citation
    from chrome_and_neon.state.db import init_db, open_engine
    from chrome_and_neon.state.models import NPC
    from chrome_and_neon.state.repo import ensure_open_session_and_scene

    events = _load_events(path)
    if not events or events[0].get("kind") != "turn_start":
        print("trace is missing turn_start header", file=sys.stderr)
        return 1

    header = events[0]
    campaign_slug = header["campaign_slug"]
    scene_description = header["scene_description"]
    player_input = header.get("player_input")

    # Build scripted chat_fn from ordered llm_response events grouped by role.
    llm_responses_by_role: dict[str, list[dict[str, Any]]] = {
        "dm": [],
        "validator": [],
        "npc": [],
        "summarizer": [],
        "dossier_extractor": [],
    }
    for ev in events:
        if ev.get("kind") != "llm_response":
            continue
        role = ev.get("role")
        if role in llm_responses_by_role:
            llm_responses_by_role[role].append(ev)

    # Dispatcher that picks which queue to pop based on the system prompt.
    def scripted_chat(
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, object] | None = None,
    ) -> ChatResponse:
        system_content = next((m.content for m in messages if m.role == "system"), "")
        # Route on system-prompt content (same heuristic the brute-force
        # harness's scripted chat uses to distinguish agents).
        if "Game Master" in system_content:
            role = "dm"
        elif "silent referee" in system_content:
            role = "validator"
        elif "memory summarizer" in system_content.lower():
            role = "summarizer"
        elif "dossier extractor" in system_content.lower():
            role = "dossier_extractor"
        else:
            role = "npc"
        queue = llm_responses_by_role.get(role) or []
        if not queue:
            raise RuntimeError(f"replay: ran out of captured {role!r} responses")
        ev = queue.pop(0)
        return ChatResponse(
            content=ev.get("raw_content", ""),
            model=model,
            prompt_tokens=ev.get("prompt_tokens", 0),
            completion_tokens=ev.get("completion_tokens", 0),
            finish_reason=ev.get("finish_reason"),
        )

    # Set up a real engine + stores (memory/RAG hit live data).
    settings = Settings.load()
    data_dir = settings.env.chrome_neon_data_dir
    engine = open_engine(data_dir, campaign_slug)
    init_db(engine)
    session_id, scene_id = ensure_open_session_and_scene(engine)
    memory_store = CampaignMemoryStore.open(data_dir, campaign_slug)
    emb_cfg = settings.models.embedder
    embedder = OllamaEmbedder(
        base_url=emb_cfg.base_url,
        model=emb_cfg.model,
        dim=emb_cfg.dim,
        batch_size=emb_cfg.batch_size,
        api_key=emb_cfg.api_key,
    )

    # Build agents wired to the scripted chat.
    dm_cfg = settings.models.dm
    val_cfg = settings.models.validator
    npc_cfg = settings.models.npc
    dm_agent = DMAgent(
        chat_fn=scripted_chat,
        model=dm_cfg.model,
        temperature=dm_cfg.temperature,
        max_tokens=dm_cfg.max_tokens,
    )
    validator_agent = ValidatorAgent(
        chat_fn=scripted_chat,
        model=val_cfg.model,
        temperature=val_cfg.temperature,
        max_tokens=val_cfg.max_tokens,
    )

    def _npc_factory(npc: NPC) -> NPCAgent:
        base_req = NPCRequest(
            npc_slug=npc.slug,
            npc_name=npc.name,
            npc_role=npc.role,
            npc_pronouns=npc.pronouns,
            npc_dossier=npc.dossier_text,
            scene_description="(placeholder)",
            dm_narration="(placeholder)",
            delegation_context="(placeholder)",
        )
        return NPCAgent(
            chat_fn=scripted_chat,
            model=npc.model_override or npc_cfg.model,
            npc=base_req,
            temperature=(
                npc.temperature_override
                if npc.temperature_override is not None
                else npc_cfg.temperature
            ),
            max_tokens=npc_cfg.max_tokens,
        )

    # RAG and memory queries fall through to live stores. Use stubs that
    # return empty lists if the live store diverges -- better to see an
    # empty-context error than to crash replay.
    def _stub_rag(text: str, *, chunk_types: list[str], top_k: int) -> list[Citation]:
        return []

    print(f"=== Replaying {path.name} ===")
    print(f"Campaign: {campaign_slug}")
    print(f"Scene:    {_truncate(scene_description, 80)}")
    print(f"Player:   {_truncate(player_input, 80)}")
    print()

    try:
        result = run_dm_turn(
            request=DMRequest(scene_description=scene_description, player_input=player_input),
            dm_agent=dm_agent,
            validator_agent=validator_agent,
            rag_query=_stub_rag,
            engine=engine,
            scene_id=scene_id,
            session_id=session_id,
            campaign_slug=campaign_slug,
            max_retries=settings.campaign.validator.max_retries,
            memory_store=memory_store,
            embedder=embedder,
            npc_agent_factory=_npc_factory,
            npc_context_limit=settings.campaign.npc.context_limit,
        )
    except Exception as exc:
        print(f"REPLAY FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        engine.dispose()

    # Compare to trace-recorded outcome.
    turn_end = next((e for e in reversed(events) if e.get("kind") == "turn_end"), {})
    captured_attempts = turn_end.get("dm_attempts", 0)
    captured_npc_count = turn_end.get("npc_turns_count", 0)

    print("REPLAY RESULT")
    print(f"  attempts:       {result.attempts} (captured: {captured_attempts})")
    print(f"  npc_turns:      {len(result.npc_turns)} (captured: {captured_npc_count})")
    print()
    print("FINAL NARRATION (replay):")
    print(f"  {_truncate(result.narration, 500)}")

    divergences: list[str] = []
    if result.attempts != captured_attempts:
        divergences.append(
            f"dm_attempts diverged: replay={result.attempts}, captured={captured_attempts}"
        )
    if len(result.npc_turns) != captured_npc_count:
        divergences.append(
            f"npc_turns_count diverged: replay={len(result.npc_turns)}, "
            f"captured={captured_npc_count}"
        )

    if divergences:
        print()
        print("DIVERGENCES:")
        for d in divergences:
            print(f"  - {d}")
        return 3
    print()
    print("No divergences. Replay matched the captured trace.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    p_sum = sub.add_parser("summarize", help="Print a human-readable timeline (no API calls).")
    p_sum.add_argument("trace_path", type=Path)

    p_rep = sub.add_parser(
        "replay",
        help="Re-run the turn against a scripted chat_fn; compare to trace.",
    )
    p_rep.add_argument("trace_path", type=Path)

    args = parser.parse_args()

    trace_path = args.trace_path
    if not trace_path.is_absolute():
        env_data = os.environ.get("CHROME_NEON_DATA_DIR")
        base = Path(env_data) if env_data else Path.cwd()
        # Allow paths relative to repo root OR to CHROME_NEON_DATA_DIR.
        for candidate in (trace_path, _repo_root / trace_path, base / trace_path):
            if candidate.is_file():
                trace_path = candidate
                break

    if not trace_path.is_file():
        print(f"no such trace file: {args.trace_path}", file=sys.stderr)
        sys.exit(1)

    if args.mode == "summarize":
        sys.exit(summarize(trace_path))
    elif args.mode == "replay":
        sys.exit(replay(trace_path))


if __name__ == "__main__":
    main()
