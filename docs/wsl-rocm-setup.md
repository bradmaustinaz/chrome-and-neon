# WSL2 + ROCm setup for marker-pdf GPU acceleration

End-to-end procedure for running marker on an AMD Radeon RX 7900 XTX via WSL2.
Tested 2026-04-18 on Windows 11 + Adrenalin 26.2.2 + ROCm 7.2.2 + librocdxg 1.1.1.

## TL;DR — the three parts you need

1. **Windows driver:** Adrenalin 26.2.2 (not the latest 26.3.1 — stick with the doc-validated version).
2. **WSL Ubuntu + ROCm userspace + AMD torch wheel** (automatable; done in this repo's setup).
3. **`librocdxg`** — AMD's open-source DXG bridge, built from source inside WSL. *This is the piece most guides skip.*

After all three, set `HSA_ENABLE_DXG_DETECTION=1` and `torch.cuda.is_available()` returns True.

---

## Part 1 — Windows side

1. Download **AMD Software: Adrenalin Edition 26.2.2 for WSL2** from the release notes page:
   https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-26-2-2.html
2. Install it (this is a standard Adrenalin driver, not a separate ROCm installer — AMD bundles the WSL support into this specific build).
3. **Reboot Windows.** WSL only picks up the new driver bits at Windows boot, not at `wsl --shutdown`.

Verify: `powershell.exe -Command "Get-WmiObject Win32_VideoController | Select Name, DriverVersion"` should show DriverVersion starting with `32.0.23027` (the 26.2.2 build).

---

## Part 2 — WSL Ubuntu + ROCm

Inside an Ubuntu 24.04 WSL distro (create via `wsl --install Ubuntu-24.04 --no-launch`; create a user with `useradd -m -s /bin/bash -G sudo <name>`):

### 2a. Enable WSL2 mirrored networking

So WSL can reach Windows Ollama on `localhost:11434`. Put this in `%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
networkingMode=mirrored
```

Then `wsl --shutdown` and relaunch.

### 2b. Install ROCm 7.2.2 userspace

```bash
sudo mkdir -p /etc/apt/keyrings
wget -qO - https://repo.radeon.com/rocm/rocm.gpg.key | sudo gpg --dearmor -o /etc/apt/keyrings/rocm.gpg
echo 'deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.2 noble main' | sudo tee /etc/apt/sources.list.d/rocm.list
sudo apt-get update
sudo apt-get install -y rocm-libs rocm-utils cmake build-essential
echo '/opt/rocm/lib' | sudo tee /etc/ld.so.conf.d/rocm.conf
sudo ldconfig
```

### 2c. Install AMD's ROCm-for-WSL torch wheels

```bash
# Create venv, e.g. with uv
uv venv --python 3.12
source .venv/bin/activate
uv pip install \
    'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2/torch-2.10.0%2Brocm7.2.2.lw.git40d237bf-cp312-cp312-linux_x86_64.whl' \
    'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2/triton-3.6.0%2Brocm7.2.2.git4ed88892-cp312-cp312-linux_x86_64.whl' \
    'https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2/torchvision-0.25.0%2Brocm7.2.2.git82df5f59-cp312-cp312-linux_x86_64.whl'
```

---

## Part 3 — `librocdxg` (the missing piece most guides skip)

Without this, `torch.cuda.is_available()` returns `False` even with all the above done. It's a user-mode translation layer between ROCm's HSA runtime and Windows' DXG kernel. AMD ships it as source-only at https://github.com/ROCm/librocdxg — you compile it locally against the Windows SDK headers.

### 3a. Prereqs

- Windows SDK must be installed on Windows at `C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0\` (install via Visual Studio Installer → "Desktop development with C++" workload, or standalone from Microsoft).

### 3b. Build

```bash
git clone https://github.com/ROCm/librocdxg.git ~/librocdxg
cd ~/librocdxg

# AMD's quickstart only lists ${win_sdk}/shared as the include path, but the code
# also needs ntstatus.h which lives in /um. Pass both via CMake list syntax
# (pointed at a no-spaces symlink to the Windows SDK, since spaces trip CMake).
sudo ln -sf '/mnt/c/Program Files (x86)/Windows Kits' /tmp/winkits

mkdir -p build && cd build
cmake .. "-DWIN_SDK=/tmp/winkits/10/Include/10.0.26100.0/shared;/tmp/winkits/10/Include/10.0.26100.0/um"
make -j4
sudo make install
sudo ldconfig
```

Verify: `ldconfig -p | grep rocdxg` should show `librocdxg.so` and `librocdxg.so.1` under `/opt/rocm/lib/`.

### 3c. Enable the DXG detection path at runtime

```bash
# One-time in .bashrc:
echo 'export HSA_ENABLE_DXG_DETECTION=1' >> ~/.bashrc
source ~/.bashrc
```

Or set it inline: `HSA_ENABLE_DXG_DETECTION=1 rocminfo | head -20`.

---

## Verify

```bash
/opt/rocm/bin/rocminfo | head -40
```

Expected: an `Agent 2:` block listing your GPU (for 7900 XTX: `Name: AMD Radeon RX 7900 XTX`, ISA: `gfx1100`, ~24 GB memory).

```bash
source ~/chrome-and-neon/.venv/bin/activate
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")'
```

Expected: `True AMD Radeon RX 7900 XTX`.

---

## Running ingest

```bash
wsl -d Ubuntu-24.04
cd ~/chrome-and-neon
source .venv/bin/activate

# One book:
chrome-and-neon ingest data/rulebooks/RTG-CPR-CoreBookErratav1.25.pdf \
    --book "CP RED Errata" --type rules

# Full library (bulk script committed under scripts/):
bash ~/chrome-and-neon/ingest-all.sh
```

## Known flakiness

- **First GPU call sometimes segfaults in `libamdhip64.so`** (ROCm runtime first-run init). Observed on Cyberchair as the very first book in a fresh ingest-all run; subsequent books run fine. Workaround: re-run the failing book with `--replace` afterwards, or do one throwaway `python -c 'import torch; torch.cuda.synchronize()'` before the real ingest starts.
- **dmesg will show `misc dxg: dxgk: dxgkio_query_adapter_info: Ioctl failed: -22`** during librocdxg probing. These are benign — normal WSL DXG driver probing.

## Layout conventions

- **Rulebooks** are symlinked from `/mnt/e/Claude\ Code/chrome-and-neon/data/rulebooks` to the Linux-side project dir so PDFs aren't duplicated.
- **Chroma DB** lives native in Linux (`~/chrome-and-neon/data/chroma/`) — the Windows-side data/chroma gets ignored in git. If you want queries from Windows too, rsync the Linux chroma dir over. Or just run queries from WSL.
- **`.env` must be copied** from the Windows project dir to the WSL one for narrate/chat commands:
  ```bash
  cp /mnt/e/Claude\ Code/chrome-and-neon/.env ~/chrome-and-neon/.env
  ```

## Fallback paths

- **Cloud GPU rental** (runpod / vast) — skip the driver install entirely, $0.50/hr for a one-time bulk ingest.
- **Native Linux or dual-boot** — if the WSL path ever breaks under a driver update, native Linux doesn't need librocdxg (uses `/dev/kfd` directly).
- **CPU ingest** — marker works fine on CPU, just slow (~30s-3min per page depending on PDF density).
