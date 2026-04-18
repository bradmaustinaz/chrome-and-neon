# Overnight ingest — kicking it off before bed

This is the paste-these-commands doc for launching the full-library ingest unattended. Full setup background lives in `docs/wsl-rocm-setup.md`.

## State as of 2026-04-18 evening

- WSL + ROCm + librocdxg + AMD torch all working; `torch.cuda.is_available() == True` in a fresh shell
- **`scripts/ingest-all.sh` has pre-flight GPU check + warmup** to absorb the segfault-on-first-ROCm-call before any real book work
- Chroma is empty (`~/chrome-and-neon/data/chroma/` wiped); first successful run will populate it from scratch
- Cyberchair is the last book in the queue (workaround for first-init segfault)

## Before you launch — do these ONCE

1. **Close every WSL shell you have open**, then from a Windows shell:
   ```powershell
   wsl --shutdown
   ```
   This resets ROCm state. Do this even if "nothing's broken" — GPU context can degrade across sessions invisibly.

2. *(Optional but recommended if the last run was buggy)* **Reboot Windows.** Fully resets the AMD driver. Quick (~1 min) and worth it if ROCm felt wonky.

## Launch

Open **one** terminal (cmd, PowerShell, or Git Bash — doesn't matter) and paste:

```bash
wsl -d Ubuntu-24.04 -- bash -c '
  cd ~/chrome-and-neon && \
  cp "/mnt/e/Claude Code/chrome-and-neon/scripts/ingest-all.sh" ingest-all.sh && \
  chmod +x ingest-all.sh && \
  rm -f ~/ingest-all.log /tmp/ingest-*.log && \
  nohup bash ingest-all.sh > ~/ingest-all.log 2>&1 & \
  disown
'
```

Then you can close that terminal — `nohup` + `disown` detaches it from the shell, and it keeps running as long as WSL stays up.

## Check progress anytime

From any Windows terminal:

```bash
wsl -- tail -f /home/bradley/ingest-all.log
```

Or for a one-shot peek:

```bash
wsl -- bash -c 'tail -30 /home/bradley/ingest-all.log; echo "---"; source /home/bradley/chrome-and-neon/.venv/bin/activate && python -c "
from chrome_and_neon.rag.store import RulebookStore
from pathlib import Path
from collections import Counter
s = RulebookStore.open(Path(\"/home/bradley/chrome-and-neon/data\"))
r = s._collection.get(include=[\"metadatas\"])
c = Counter(m[\"book\"] for m in r[\"metadatas\"])
print(f\"total chunks: {s.count()}\")
for b, n in sorted(c.items()): print(f\"  {b}: {n}\")
"'
```

## Stop it mid-flight

```bash
wsl -- bash -c 'ps -ef | awk "/bin\/chrome-and-neon ingest/ && !/awk/ {print \$2}" | xargs -r sudo kill -KILL; ps -ef | awk "/ingest-all\.sh/ && !/awk/ {print \$2}" | xargs -r sudo kill -KILL'
```

Deterministic chunk IDs mean the book that was mid-ingest will have partial chunks in Chroma; the next run with the same book upserts the same IDs, so re-running the script fully is safe — no orphans, no duplicates.

## Expected timings (GPU, 7900 XTX)

Based on the partial runs we've seen:

| Book | Pages | Est GPU wall time |
|---|---|---|
| Elflines Online | 6 | 5-10 min |
| Elflines Online Ep1 | ~40 | 20-40 min |
| Red Chrome Cargo | ~30 | 15-30 min |
| Single Shot Pack | ~40 | 20-40 min |
| Single Player Mode | ~50 | 25-50 min |
| Hardened Mooks | 5 (dense) | 10-20 min |
| Cyberpunk RED Core | ~450 | 3-5 hrs |
| Night City 2045 | ~200 | 1.5-3 hrs |
| Cyberchair (last) | 3 | 2-5 min |

**Rough total: 6-12 hours.** Overnight is the right window.

## Known rough edges

- **First ROCm call segfaults** when the context is truly fresh. `ingest-all.sh` now does a matmul warmup at startup to catch this; if it dies at warmup, just re-launch — the second time it doesn't reproduce.
- **tqdm output looks frozen** for minutes at a time because marker doesn't flush stdout between progress ticks. Looking "stuck" for 5-10 min is normal.
- **ROCm state can degrade** across repeated kill-and-restart cycles (GPU throughput drops). Cure: `wsl --shutdown` (clears) or Windows reboot (definitive).
- **CPU fallback works.** If GPU gives up, marker transparently falls back to CPU — just slower, still correct.

## If it's still going in the morning

Tail the log. If the process is still up and CPU time is accumulating, let it finish. If it's wedged (CPU time not advancing for 30+ min across checks), kill + `wsl --shutdown` + re-run.

## When it finishes

- The log will end with `=== ingest-all finished at <time> ===` and a `total chunks in store: N` line.
- Chroma lives at `~/chrome-and-neon/data/chroma/` (Linux-native path). Queries can run from inside WSL — no need to copy anything back to Windows unless you want to.
- To query from WSL: `wsl -d Ubuntu-24.04 -- bash -c 'cd ~/chrome-and-neon && source .venv/bin/activate && chrome-and-neon rag-query "critical injuries" --type rules --top-k 3'`

## What we learned this session (post-mortem notes)

- **Cyberchair segfaults on the very first GPU call** — workaround is to run it last (done) plus the new matmul warmup should catch it explicitly.
- **Elflines ran at ~5.5 min the first successful run** but degraded to ~60+ min after the kill/restart cycles. GPU context state matters; fresh `wsl --shutdown` seems to restore throughput. Hence the "do this once" prerequisite at the top.
- **`torch.cuda.is_available()` returns False in `bash -c` non-interactive shells** unless `HSA_ENABLE_DXG_DETECTION=1` is explicitly exported. The ingest script does this; if you roll your own invocation, set it yourself.
