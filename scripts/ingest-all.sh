#!/bin/bash
# Ingest every rulebook in data/rulebooks/ into the RAG store.
# Runs from inside WSL. Small books first so we get breadth if interrupted.
set -u
# Clean inherited PATH (Windows paths w/ spaces leak in via WSL interop)
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$HOME/.local/bin"
# ROCm-on-WSL needs this to discover the GPU through librocdxg (the DXG bridge)
export HSA_ENABLE_DXG_DETECTION=1
cd "$HOME/chrome-and-neon"
# activate AFTER fixing PATH so the venv's bin dir ends up prepended (not overwritten)
source .venv/bin/activate

# Pre-flight: report GPU state, then do a tiny torch warmup so the segfault-on-
# first-ROCm-call lands here (as "warmup failed") rather than killing the first
# real book mid-ingest.
echo "=== pre-flight GPU check ==="
python -c "
import torch
print(f'cuda: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'device: {torch.cuda.get_device_name(0)}')
    # warmup
    try:
        x = torch.randn(256, 256, device='cuda')
        y = (x @ x).sum().item()
        print(f'warmup matmul OK, sum={y:.2f}')
    except Exception as e:
        print(f'WARMUP FAILED: {e}')
else:
    print('WARNING: ingest will run on CPU (much slower)')
" 2>&1
echo "=== /pre-flight ==="
echo ""

# pipe-delimited: pdf_filename|book_label|chunk_type
# Order: smallest first for breadth, BUT Cyberchair moved to LAST because the
# very first GPU call in a fresh ROCm session tends to segfault in
# libamdhip64.so (first-run init bug on WSL). Running a "real" book first
# warms up ROCm and lets Cyberchair ingest cleanly afterwards.
JOBS='RTG-CPR-ElflinesOnline.pdf|Elflines Online|adventure
RTG-CPR-ElflinesOnlineEP1.pdf|Elflines Online Ep1|adventure
RTG-CPR-RedChromeCargo-RED.pdf|Red Chrome Cargo|adventure
RTG-CPRed-SingleShotPackv1.1.pdf|Single Shot Pack|adventure
RTG-CPR-SinglePlayerModev1_0.pdf|Single Player Mode|solo_rules
RTG-CPR-HardenedMooks.pdf|Hardened Mooks|npc_dossier
RTG-CPR-CyberpunkRedCore-Digitalv1.25.pdf|Cyberpunk RED Core|rules
RTG-CPR-Night_City_2045-150dpi.pdf|Night City 2045|lore
RTG-CPR-Cyberchairv1.1.pdf|Cyberchair|rules'

echo "=== ingest-all started at $(date -Iseconds) ==="
echo ""

while IFS='|' read -r pdf book type; do
    [ -z "$pdf" ] && continue
    echo "=== [$(date -Iseconds)] $book ($type) ==="
    start=$(date +%s)
    # Run ingest; keep full output + a targeted summary line in the main log.
    chrome-and-neon ingest "data/rulebooks/$pdf" --book "$book" --type "$type" > "/tmp/ingest-${book// /-}.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ]; then
        grep -E '^Ingested' "/tmp/ingest-${book// /-}.log" | head -1
    else
        echo "FAILED (exit $rc) — see /tmp/ingest-${book// /-}.log"
        tail -5 "/tmp/ingest-${book// /-}.log"
    fi
    end=$(date +%s)
    elapsed=$((end - start))
    echo "=== $book done in ${elapsed}s (finished $(date -Iseconds)) ==="
    echo ""
done <<< "$JOBS"

echo "=== ingest-all finished at $(date -Iseconds) ==="
python -c 'from chrome_and_neon.rag.store import RulebookStore; from pathlib import Path; s = RulebookStore.open(Path("data")); print(f"total chunks in store: {s.count()}")'
