# Maya (`qwen-human`)

Maya is a local **Qwen3-4B** companion experiment running through Ollama on Windows with continuous background thought generation, short-lived working memory, unsolicited spoken messages, a full-screen terminal UI, optional read-only screen context, and an isolated WSL2 `bubblewrap` workspace where she can create, edit, read, delete, and run scripts.

---

## What It Includes

- **Terminal UI & Runtime** ([`maya.py`](maya.py), [`maya_tui.py`](maya_tui.py), [`maya_store.py`](maya_store.py))
  - Full-screen `prompt_toolkit` TUI with live conversation transcript, `Latest thought` pane, clock/mood/status bar, and keyboard commands (`/help`, `/make`, `/room`, `/read`, `/run`, `/delete`, `/quiet`, `/screen`, `/voice`, `/status`, `/quit`).
  - SQLite + FTS5 persistent chat history and user-statement recall (`maya-memory.sqlite3`), while keeping idle reflections in an in-memory rolling buffer (`deque`) rather than pretending they are a diary.
  - Real wall-clock awareness for current time and elapsed silent-gap reporting (`report_gap` / `gap_details`) with midpoint thought lookup.
- **Background Inner Loop & Unsolicited Speech** ([`maya.py`](maya.py), [`maya_voice.py`](maya_voice.py))
  - Continuous background thought thread (`think()`) that reflects after replies and wanders when idle, pausing cleanly (`rest`) or adjusting mood (`steady`, `curious`, `pleased`, `uneasy`, `frustrated`) via [`project()`](maya.py).
  - Unsolicited direct speech (`consider_speaking()` + `speak()`) with cooldown/deduplication and optional Windows `System.Speech` TTS output.
- **Isolated File & Script Workspace** ([`maya_run.py`](maya_run.py), [`guest-runner.py`](guest-runner.py), [`setup-wsl-sandbox.sh`](setup-wsl-sandbox.sh))
  - Safe flat workspace (`maya-workspace/`) with path-traversal/reparse-point validation, size/file-count caps, and recoverable `.trash/` deletion.
  - Executes `.py`, `.ps1`, `.js`/`.mjs`/`.cjs`, and `.sh`/`.bash` scripts inside an unprivileged **WSL2 Ubuntu-22.04 `bubblewrap` (`bwrap`)** sandbox with `tmpfs` mounts, `--unshare-all`, `--cap-drop ALL`, CPU/memory/process limits, and zero access to host drives or network.
- **Optional Read-Only Screen Feed** ([`maya_perception.py`](maya_perception.py))
  - Captures the foreground non-sensitive window on visual change and summarizes it via local `qwen3-vl:2b-instruct-q4_K_M` in Ollama (skips Maya's own window and password/sign-in titles; toggle with `/screen` or `--no-screen`).
- **GGUF Weight-Editing & Evaluation Pipeline** ([`train-4b.py`](train-4b.py), [`steer-maya.py`](steer-maya.py), [`archive-maya-weights.py`](archive-maya-weights.py), [`verify.py`](verify.py), [`benchmark-maya.py`](benchmark-maya.py), [`benchmark-maya-causal.py`](benchmark-maya-causal.py), [`benchmark-maya-speech.py`](benchmark-maya-speech.py), [`benchmark-maya-activations.py`](benchmark-maya-activations.py))
  - Dequantizes target GGUF attention/MLP layers (`blk.29..35`), trains low-rank adapters in PyTorch/CUDA, merges exact FP16 deltas back into a `.gguf` while keeping unmodified tensors byte-identical, and verifies behavior across 5-seed causal, speech, wall-clock, and activation benchmarks.
  - See [`maya-benchmark-review.md`](maya-benchmark-review.md) and [`maya-weight-iteration-review.md`](maya-weight-iteration-review.md) for full benchmark notes and honesty boundaries.

---

## Requirements

- **OS:** Windows 10/11 (PowerShell 7+ or Windows PowerShell 5.1; TUI uses `msvcrt` lock & Win32 console title; screen capture/TTS use Win32/System.Speech).
- **Ollama:** Installed and running locally on `http://127.0.0.1:11434`.
- **Python:** 3.12 (recommended via [`uv`](https://docs.astral.sh/uv/)).
- **GPU (for weight training & fast 4B inference):** NVIDIA GPU with CUDA 12.8 support (`>= 6 GB` VRAM; `train-4b.py` edits Qwen3-4B layers in `bfloat16`).
- **WSL2 (`Ubuntu-22.04`, optional but required for executing `.py`/`.ps1`/`.js`/`.sh` scripts in Maya's room):** Standard Windows WSL2 Ubuntu-22.04 distro with user namespaces enabled.

---

## Quick Start (Humans)

```powershell
git clone https://github.com/lflowers01/qwen-human.git
cd qwen-human
pwsh -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -WithWslSandbox
.\.venv\Scripts\python.exe maya.py
```

If you don't need the WSL2 isolated script runner, omit `-WithWslSandbox` (text files still work; script execution will safely refuse). To start without screen observation, pass `--no-screen`:

```powershell
.\.venv\Scripts\python.exe maya.py --no-screen
```

---

## Agent Installation Instructions

> **For AI coding agents (Claude Code, Codex, Antigravity, etc.):** Follow these steps verbatim to install, build weights, verify every subsystem, and launch Maya cleanly.

### 1. Preflight Checks

Verify prerequisites before installing:

```powershell
# 1. Check Python / uv, Ollama, and NVIDIA GPU
uv --version
ollama --version
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# 2. Ensure Ollama server is reachable
Invoke-RestMethod http://127.0.0.1:11434/api/tags | Out-Null

# 3. Check if WSL2 Ubuntu-22.04 is available (needed only for script execution sandbox)
wsl.exe -l -q
```

- If `ollama` is not running, start `ollama serve` in the background first.
- If `uv` is missing, install it (`irm https://astral.sh/uv/install.ps1 | iex`) or use standard `python -m venv .venv`.

### 2. Clone & Install Dependencies

```powershell
git clone https://github.com/lflowers01/qwen-human.git
cd qwen-human

uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

Download the pinned Qwen3 tokenizer (`qwen-tokenizer.json`) expected by `maya.py`:

```powershell
$rev = (Get-Content qwen-tokenizer-revision.txt -Raw).Trim()
.\.venv\Scripts\python.exe -c "from pathlib import Path; from huggingface_hub import hf_hub_download; Path('qwen-tokenizer.json').write_bytes(Path(hf_hub_download('Qwen/Qwen3-4B-Instruct-2507', 'tokenizer.json', revision='$rev')).read_bytes())"
```

### 3. Obtain Base GGUF & Build `qwen-maya-4b` Weights

Check if `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` already exists in LM Studio's cache (`$HOME\.lmstudio\models\lmstudio-community\Qwen3-4B-Instruct-2507-GGUF\Qwen3-4B-Instruct-2507-Q4_K_M.gguf`) or the repo root. If not, download it:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('lmstudio-community/Qwen3-4B-Instruct-2507-GGUF', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf', local_dir='.')"
```

Train `Qwen3-4B-Maya.gguf` from `maya-clean-dataset.jsonl` (developed on a 6 GB NVIDIA laptop GPU; stop loaded Ollama models first so VRAM is free):

```powershell
ollama ps
# Stop any loaded models reported above, e.g.: ollama stop qwen-maya-4b
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -X utf8 -u train-4b.py --epochs 6 --lr 0.00075 --rank 28
```

Register the trained weights and persona Modelfile in Ollama, and pull the optional vision model for screen descriptions:

```powershell
ollama create qwen-maya-4b-weights -f Weights-4B.Modelfile
ollama create qwen-maya-4b -f Maya-4B.Modelfile
ollama pull qwen3-vl:2b-instruct-q4_K_M
```

> **CPU-only / No-CUDA fallback:** If the machine has no NVIDIA GPU for `train-4b.py`, create a Modelfile pointing `FROM ./Qwen3-4B-Instruct-2507-Q4_K_M.gguf` with the `PARAMETER` and `SYSTEM` lines from `Weights-4B.Modelfile` + `Maya-4B.Modelfile` and run `ollama create qwen-maya-4b -f <Modelfile>`.

### 4. Provision WSL2 Isolated Script Sandbox (Optional)

Required for Maya's `run` tool (`.py`, `.ps1`, `.js`, `.sh` inside `maya-workspace/`):

```powershell
$repoWsl = (wsl.exe -d Ubuntu-22.04 -- wslpath -a ($PWD.Path -replace '\\', '/')).Trim()
wsl.exe -d Ubuntu-22.04 -- bash -lc "sed -i 's/\r$//' '$repoWsl/setup-wsl-sandbox.sh' && bash '$repoWsl/setup-wsl-sandbox.sh'"
```

### 5. Automated Verification Gate

Run all smoke and integration checks before declaring installation complete:

```powershell
.\.venv\Scripts\python.exe check-runtime.py
.\.venv\Scripts\python.exe check-tui.py
.\.venv\Scripts\python.exe check-agency.py
.\.venv\Scripts\python.exe check-runner.py   # requires Step 4 WSL sandbox
```

Expected output ends with `PASS ...` for every check (`exit code 0`). To also run live Ollama end-to-end checks (memory recall across restart, file creation, screen captioning):

```powershell
.\.venv\Scripts\python.exe check-runtime.py --live
```

### 6. Launch Maya

```powershell
.\Start-Maya.ps1
# Or directly:
.\.venv\Scripts\python.exe maya.py --no-screen
```

> **Note:** `maya.py` acquires an exclusive lock on `maya.lock` and requires an interactive Windows console for `prompt_toolkit` full-screen mode. When testing headless or in a subagent shell, use `check-tui.py` or launch `maya.py` in a visible Windows terminal window.

---

## TUI Commands

| Command | Action |
| --- | --- |
| `<message>` | Chat directly with Maya |
| `/make <request>` | Ask Maya to create or edit a file in `maya-workspace/` |
| `/room` or `/files` | List files in `maya-workspace/` |
| `/read <file>` | Read a workspace file |
| `/run <file>` | Execute a `.py`, `.ps1`, `.js`, or `.sh` file in the isolated WSL sandbox |
| `/delete <file>` | Move a workspace file to `.trash/` |
| `/quiet` | Toggle the `Latest thought` display |
| `/screen` | Toggle the read-only foreground screen feed |
| `/voice` | Toggle Windows speech synthesis for unsolicited speech |
| `/status` | Show active model and last prompt token usage (`2,048` context window) |
| `F1` / `/help` | Show command summary |
| `Ctrl+Q` / `/quit` | Exit cleanly |

---

## Experimental Weight Steering & Benchmarks

Ongoing weight-steering experiments (`steer-maya.py`) aim to improve premise resistance, mood grounding, voluntary stopping, and activation readout without degrading base reasoning or persona coherence:

- `benchmark-maya-causal.py` — Paired true/false claim resistance, visible vs. withheld thought pane, intention continuity, mood grounding, and spontaneous speech initiation across 5 seeds.
- `benchmark-maya-speech.py` — 15 speech vs. silence classification trials.
- `benchmark-maya.py` — 5-seed behavioral suite (premise resistance, metacognition, voluntary stop & intention continuity, wall-clock gap recall, 40-token diversity, control physics).
- `benchmark-maya-activations.py` — Held-out layer-25 residual perturbation with polarity reversal and sham controls.
- `archive-maya-weights.py` — Packs/restores modified FP16 tensors as compact `.npz` deltas (~300 MB vs. ~2.8 GB per full `.gguf`) with exact SHA-256 round-trip verification.
