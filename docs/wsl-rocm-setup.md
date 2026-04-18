# WSL2 + ROCm setup for marker-pdf GPU acceleration

This doc captures the state left after the 2026-04-18 autonomous setup session.

## TL;DR

| Piece | State |
|---|---|
| WSL2 Ubuntu 24.04 | Installed |
| Dev user `bradley` with passwordless sudo | Created |
| ROCm 7.2.2 userspace at `/opt/rocm-7.2.2` | Installed |
| AMD `torch==2.10.0+rocm7.2.2` WSL wheel | Installed |
| Project cloned at `~/chrome-and-neon` (in WSL) | Done |
| Project deps (marker, chroma, pydantic, …) installed | Done |
| `uv run chrome-and-neon --help` works in WSL | Yes |
| **`torch.cuda.is_available()`** | **False — blocked** |

**Blocker:** `rocminfo` reports `WSL environment detected` → `hsa_init Failed, possibly no supported GPU devices`. `/dev/dxg` is present and `libdxcore.so` is loaded, but `/usr/lib/wsl/drivers/` contains AMD *audio* drivers (`amdafd`, `amdfdans`) and **not** the AMD graphics/compute driver (`amdkmdag`, `amdxc64`). Windows isn't registering GPU compute with WSL.

## The one Windows-side fix you need

Your Windows Adrenalin driver needs to be a version that ships the **ROCm-on-WSL compute driver**. Historically:

- Base Adrenalin (Home Edition) → desktop GPU works; **no WSL ROCm**
- "AMD Software: Radeon PRO Edition" or the *AMD ROCm for Windows / WSL* installer → includes the WSL ROCm compute shim

**Option 1 — Latest Adrenalin with ROCm for WSL (preferred):**
1. Visit https://www.amd.com/en/support/download/drivers.html → pick RX 7900 XTX
2. Download the *latest* Adrenalin (25.x series should include WSL ROCm; verify the release notes explicitly say "ROCm on WSL")
3. Install. Reboot.

**Option 2 — AMD's dedicated "ROCm for Radeon WSL" installer:**
1. Check https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/wsl/install-radeon.html for the current Windows-side installer download link
2. Run it. This specifically adds the WSL compute driver alongside regular Adrenalin.

After the driver change + reboot, re-verify:

```bash
# From Windows bash (or inside WSL)
wsl.exe -d Ubuntu-24.04 -- /opt/rocm/bin/rocminfo | head -20
```

Expected on success: rocminfo prints an `Agent 2:` block with `gfx1100` (the 7900 XTX identifier).

## How to actually run ingest in WSL (once GPU works)

```bash
# Enter the Ubuntu shell
wsl -d Ubuntu-24.04

# Inside Ubuntu
cd ~/chrome-and-neon
source .venv/bin/activate

# The rulebooks dir is symlinked to /mnt/e/Claude\ Code/chrome-and-neon/data/rulebooks
# so you don't need to copy PDFs
ls data/rulebooks/

# Quick GPU check
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())'

# Ingest
chrome-and-neon ingest data/rulebooks/RTG-CPR-HardenedMooks.pdf \
    --book "Hardened Mooks" --type npc_dossier
```

## Layout decisions made

- **Symlinked rulebooks** (`~/chrome-and-neon/data/rulebooks -> /mnt/e/...`) so PDFs aren't duplicated between Windows and WSL.
- **Native Linux Chroma dir** at `~/chrome-and-neon/data/chroma/` (not on `/mnt/e`) because WSL's /mnt/e I/O is slow for SQLite. After a full ingest, you can rsync it back if you want the chroma index visible from Windows, or just always run rag-query from inside WSL.
- **Separate venv** at `~/chrome-and-neon/.venv/`. The Windows side has its own `.venv` at `E:\Claude Code\chrome-and-neon\.venv\`. They don't collide because one is Linux and the other is Windows. Both reference the same source tree (the WSL one is a `git clone` of the Windows repo, so pulling/pushing from either side keeps them in sync).
- **No `.env` in WSL yet.** When you first use embedder or narrate, copy over your `OPENROUTER_API_KEY`:
  ```bash
  cp /mnt/e/Claude\ Code/chrome-and-neon/.env ~/chrome-and-neon/.env
  ```

## What marker actually installed

- AMD ROCm torch wheels from `https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2/`:
  - `torch==2.10.0+rocm7.2.2.lw.git40d237bf` (matches marker's pin)
  - `torchvision==0.25.0+rocm7.2.2.git82df5f59`
  - `triton==3.6.0+rocm7.2.2.git4ed88892`
- ROCm 7.2.2 from `https://repo.radeon.com/rocm/apt/7.2.2` (apt repo):
  - `rocm-libs`, `rocm-utils`, `rocm-core`, `rocm-cmake`, `rocm-smi-lib`, `rocminfo`
- `/etc/ld.so.conf.d/rocm.conf` → adds `/opt/rocm/lib` to the dynamic linker path

Total ROCm install: **~15 GB** (in `/opt/rocm-7.2.2/` and the `.venv/lib/python3.12/site-packages/torch/` dir).

## Fallback paths if the driver fix doesn't pan out

1. **Cloud GPU rental (runpod / vast.ai / lambda labs)** — rent a 3090/4090 for ~$0.50/hr, ssh in, `rsync` PDFs, run ingest, `rsync` `data/chroma/` back. One-time setup ~30 min, per-book ingest ~1-5 min on cloud GPU. Total cost for the full library: under $5.
2. **Accept CPU ingest over a weekend** — marker on CPU is ~3.5 min/page → 27 hours for Core Rulebook. Run unattended, it eventually finishes.
3. **Dual-boot or native Linux** — ROCm on native Linux is well-supported and doesn't have the WSL-shim issue. But that's a big workflow change.

## What's left to build (unchanged)

- File-hash caching in `ingest_pdf` (skip re-runs of unchanged PDFs). Still valuable once ingest speed is tolerable.
- CLI flag to force CPU/GPU choice (right now marker auto-selects via `torch.cuda.is_available()`).
- M5 (Validator) — the next milestone.

## Where to pick up

If you fix the driver and want to keep moving, the fastest path is:

```bash
wsl -d Ubuntu-24.04
cd ~/chrome-and-neon
source .venv/bin/activate
python -c 'import torch; assert torch.cuda.is_available(), "still no GPU"'
chrome-and-neon ingest data/rulebooks/RTG-CPR-HardenedMooks.pdf --book "Hardened Mooks" --type npc_dossier
# Expect ~30-90 sec vs 18 min on CPU
```

If the ingest succeeds with clean output, you're unblocked. Move on to ingesting the full library, then file-hash caching, then M5.
