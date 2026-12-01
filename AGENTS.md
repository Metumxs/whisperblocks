# AGENTS.md – WhisperBlocks

Entry point for any AI coding agent (Codex, Gemini, Claude, Cursor, Copilot, etc.) and for new
human contributors. Read this file first, then `docs/DECISIONS.md`. End-user documentation is
`docs/README.md`; the manual setup and recovery reference is `docs/SETUP-NOTES.txt`.

Last verified against the code: 2026-12-01.

---

## 1. What this project is

WhisperBlocks is a local, offline-first batch transcription tool for Windows 10/11 with NVIDIA
GPUs. It wraps [WhisperX](https://github.com/m-bain/whisperX) (ASR, forced alignment, optional
pyannote speaker diarization) and turns audio/video into:

- `timecode-<name>--<model>.txt` (whole-second segment timestamps),
- `simple-<name>--<model>.txt` (plain text),
- `<name>--<model>.srt` (segment-level subtitles),
- optional `timecode-<name>--<model>.blocks.txt` (segments merged into ~N-second blocks for
  pasting into an LLM).

Primary use case: Ukrainian lectures and meetings. The maintainer (GitHub `Metumxs`) speaks
Ukrainian; talk to them in Ukrainian unless they write in another language.

There are two front ends over one pipeline:

1. **Console:** `install.bat` once, then `run.bat` (or drag files onto it).
2. **Desktop GUI (optional):** `WhisperBlocks.exe` or `run-gui.bat`, PySide6, added 2026-11-17.

---

## 2. Current status (snapshot)

| Area | State |
|------|-------|
| Console pipeline (`src/transcript.py`, `src/preprocess.py`) | Mature, used in production on the maintainer's PC. |
| GUI (`src/gui/`, `src/gui_main.py`, `WhisperBlocks.exe`) | Feature complete, **not yet verified on real Windows + GPU**. It was tested only on Linux (offscreen Qt, fake WhisperX) and the launcher only under Wine (normal path; its install dialogs were never exercised). Dark theme was checked only with a simulated palette. |
| Tests | 169 offline `unittest` tests, all passing (8 skip when `tomlkit` is missing). |
| Version control | The maintainer keeps the real project in a git repository with the GUI on branch `feature/gui`. A working copy given to an agent may be a plain folder without `.git`. |

Folders on the maintainer's PC (for orientation only, do not assume they exist for you):
- `D:\PROJECTS\whisperblocks` – the real project with the ~9.5 GB `.venv` (torch ~6.9 GB,
  nvidia wheels ~1.9 GB).
- `D:\PROJECTS\whisperblocks--agent` – a copy used by AI agents; it has **no `.venv`**.

---

## 3. Hard rules

1. **Secrets.** `config/config.toml` is the live config and may contain a Hugging Face token
   (`hf_token`). Never print, log, copy, commit or paste it into chat. Do not open it unless the
   task needs it; use `config/config.toml.example` to learn the schema. `HF_TOKEN` in the
   environment overrides `hf_token`. Progress events must never contain tokens.
2. **Never touch user data destructively.** Do not delete or move `.venv`, `input/`, `output/`,
   media, transcripts, `config/config.toml`, `config/prompts.toml` or `config/gui-state.ini`.
   `install.bat` intentionally refuses to delete a wrong-version `.venv`; keep it that way.
3. **Tests stay offline.** No GPU, models, network, real media, installers or extra test
   packages. ML and UI boundaries are stubbed (`tests/support.py`).
4. **Keep the install order.** CUDA PyTorch (`torch==2.8.0`, `torchaudio==2.8.0` from the
   `cu128` index, `cu126` as the documented alternative) is installed *before*
   `requirements/requirements.txt`. Never add unqualified `torch`/`torchaudio` to requirements.
   WhisperX is pinned to `3.8.6`, which requires `torch~=2.8.0`. Python is pinned to 3.12.
5. **The console workflow must not change** because of GUI work. GUI-only behaviour in
   `transcript.py` is gated by `WHISPERBLOCKS_EVENTS=1`. GUI packages live only in
   `requirements/requirements-gui.txt`; `install.bat` does not install them.
6. **Code language.** All code, identifiers, comments, log messages and commit messages are in
   English. The only exceptions are existing user-facing content: GUI strings (every `t()` call
   passes a Ukrainian and an English string) and the built-in uk/ru/en decoder prompts.
7. **Typography in new text.** Do not use the em dash. Use a spaced en dash ( – ) where a dash
   is needed and the plain hyphen-minus (-) for minus signs and ranges. Older files still contain
   em dashes; do not mass-rewrite them unless asked.
8. **Ask before** anything that cannot be undone: deleting files, rewriting git history,
   publishing, or changing the user's real `D:\PROJECTS\whisperblocks` folder.

---

## 4. Architecture

```text
             console                                   desktop GUI
  run.bat ──> .venv\python src\transcript.py     WhisperBlocks.exe (C, ~49 KB) / run-gui.bat
                        ▲                                   │ starts .venv\pythonw src\gui_main.py
                        │ same script, child process        ▼
                        └──────────── QProcess ──────── src/gui/ (PySide6)
                          WHISPERBLOCKS_EVENTS=1          │  reads "@@WB {json}" lines from stdout
                                                          │  edits config/config.toml via tomlkit
                                                          ▼
                                   config/config.toml  (single source of truth for both)
```

- **Pipeline (`src/transcript.py`).** Loads/validates TOML config (first run seeds
  `config/config.toml` from the example and exits 0), resolves inputs, builds a preflight plan,
  skips sources whose outputs already exist (unless `--overwrite`), then per file runs
  load audio → transcribe → align → optional diarize, writes outputs atomically and optionally
  calls `preprocess.py` to build blocks. torch/WhisperX are imported lazily, so `--dry-run`,
  `--check-config`, invalid configs and all-skipped batches never import ML code.
  Models are released sequentially (`finally` blocks plus `flush_vram`) to limit VRAM use.
- **CLI:** `transcript.py [files...] [--config PATH] [--overwrite] [--check-config] [--dry-run]`.
  Exit codes: 0 success, only skips or first-run seed; 1 batch/runtime/input failures;
  2 config/CLI errors.
- **Outputs** go to `output/<source-folder>/`; a `.whisperblocks-source` marker records folder
  ownership, collisions get stable hash suffixes. Writes use temp siblings + `os.replace` per
  file (`src/file_io.py`), not multi-file transactions.
- **GUI progress protocol.** With `WHISPERBLOCKS_EVENTS=1`, `transcript.py` prints lines
  `@@WB {json}` with `event` in: `plan`, `file_start`, `stage` (`load`, `transcribe`, `align`,
  `diarize`, `preprocess`), `progress` (WhisperX `progress_callback`, 0-100), `transcribed`,
  `file_done`, `summary`, `error` (`kind`: `config` or `runtime`). Parsed by `src/gui/events.py`.
- **GUI design rule.** Modules without Qt (`paths`, `config_store`, `prompts`, `events`, `i18n`,
  `catalog`) hold the logic and are unit-tested; Qt modules (`main_window`, `prompt_dialog`,
  `runner`, `theme`) stay thin. The GUI never imports WhisperX or torch; the environment check
  runs `src/gui/probe.py` in a child process.
- **Launcher (`launcher/launcher.c`).** No Python, no network, no registry. Finds its folder,
  offers `install.bat` if `.venv` is missing, offers to pip-install `requirements-gui.txt`,
  then starts `.venv\Scripts\pythonw.exe src\gui_main.py [files...]` and exits.

---

## 5. File map

| Path | Purpose |
|------|---------|
| `install.bat` | One-time setup: checks Python 3.12, creates/reuses `.venv`, CUDA torch first, then requirements, then verification. |
| `run.bat` | Console runner; passes args to `src/transcript.py`, keeps Python's exit code. |
| `run-gui.bat` | Console fallback for the exe: checks `.venv`, installs GUI packages if missing, starts the GUI. |
| `WhisperBlocks.exe` | Built launcher (tracked binary). Rebuild from `launcher/`. |
| `config/config.toml.example` | Tracked, commented config template (schema reference). |
| `config/config.toml` | Local live config, gitignored, may hold a secret token. |
| `config/prompts.toml`, `config/gui-state.ini` | Local GUI files (user prompts; window size, theme, UI language), gitignored. |
| `requirements/requirements.txt` | WhisperX 3.8.6, rich, Windows-only nvidia cuBLAS/cuDNN wheels. No torch on purpose. |
| `requirements/requirements-gui.txt` | `PySide6-Essentials>=6.8,<7`, `tomlkit>=0.12`. |
| `src/transcript.py` | Pipeline, CLI, preflight, output naming, events. |
| `src/preprocess.py` | Merges `timecode-*.txt` segments into fixed-duration blocks; also a CLI. |
| `src/file_io.py` | Atomic UTF-8 per-file writes. |
| `src/gui_main.py` | GUI entry; startup failures go to `logs/gui-error.log` and a message box. |
| `src/gui/main_window.py` | Main window: file queue, settings cards, run control, log. Largest file (~68 KB). |
| `src/gui/config_store.py` | Load/save `config.toml` with tomlkit (keeps comments, one-time `config.toml.bak`, atomic write). |
| `src/gui/prompts.py` | Prompt library: three locked built-ins (uk/en/ru) plus user prompts in `config/prompts.toml`. |
| `src/gui/prompt_dialog.py` | Prompt manager dialog. |
| `src/gui/events.py` | `@@WB` line parser and progress model. |
| `src/gui/runner.py` | QProcess wrappers for `transcript.py` and the probe; cancel kills the process tree (`taskkill /T /F` on Windows). |
| `src/gui/probe.py` | Child-process environment check (torch/CUDA/WhisperX/ffmpeg) printing one JSON line. |
| `src/gui/paths.py` | Project paths; portable `ffmpeg.exe` in `tools\ffmpeg\` is added to the child's PATH. |
| `src/gui/catalog.py`, `i18n.py`, `theme.py` | Drop-down choices, uk/en strings, Fusion style with light/dark palettes. |
| `src/gui/assets/` | `icon.png`, `icon.ico` (regenerate with `launcher/make_icon.py`, needs PySide6 + Pillow). |
| `launcher/` | `launcher.c`, `launcher.rc`, `launcher.manifest`, `build.sh` (MinGW-w64), `make_icon.py`. |
| `tests/` | `support.py` (stubs for rich/torch/WhisperX) and `test_*.py` per area; `test_gui.py` covers GUI logic and launchers statically. |
| `docs/` | `README.md` (user guide), `SETUP-NOTES.txt` (manual setup/recovery), `DECISIONS.md` (why things are the way they are), `HANDOFF-PROMPT.md` (prompt for onboarding a new agent), `LICENSE` (MIT). |
| `input/`, `output/` | User media and generated results; contents gitignored, created on startup. |

---

## 6. How to run, test and build

All commands from the project root.

**Offline checks (works on Linux/macOS/Windows, any Python 3.11+ for the test suite;
production target is 3.12):**

```bash
python -m unittest discover -s tests -v
python -c "import pathlib, tomllib; tomllib.loads(pathlib.Path('config/config.toml.example').read_text(encoding='utf-8')); print('TOML OK')"
```

The suite needs only the standard library; install `tomlkit` to run the 8 config-store tests
that otherwise skip. It does not need PySide6, rich, torch or WhisperX.

**Preview the GUI without a GPU (Linux or Windows):**

```bash
python -m pip install -r requirements/requirements-gui.txt rich
QT_QPA_PLATFORM=offscreen python src/gui_main.py   # omit the variable to see the window
```

On a minimal Linux image Qt may also need system libraries such as `libEGL`, `libxkbcommon`
and `libfontconfig`. If PySide6 fails to import, `src/gui_main.py` prints a hint and writes
`logs/gui-error.log`.

A real transcription run needs the full Windows setup (`install.bat`, FFmpeg, NVIDIA driver),
so an agent normally cannot run one. Use `run.bat --dry-run` / `--check-config` on the user's
machine for safe preflight.

**Rebuild the launcher:** `sh launcher/build.sh` (needs `x86_64-w64-mingw32-gcc` and `windres`).

---

## 7. Conventions

- Python 3.12 syntax, type hints, `pathlib`, UTF-8 everywhere, atomic writes for anything the
  user might lose.
- Keep `transcript.py` importable without ML packages (lazy imports via `load_torch()` and
  `load_whisperx()`).
- New GUI text: wrap in `t("<Ukrainian>", "<English>")` from `src/gui/i18n.py`.
- New GUI logic: put it in a Qt-free module and add a test in `tests/test_gui.py`.
- New config keys: add to `DEFAULT_CONFIG` and `validate_config` in `transcript.py`, to
  `config/config.toml.example` with a comment, to `src/gui/config_store.py` if the GUI edits it,
  and document in `docs/README.md` (Option reference).
- Update `docs/README.md` and `docs/SETUP-NOTES.txt` together when behaviour changes, and add
  a line to `docs/DECISIONS.md` for any non-obvious choice.
- Run the full offline suite before handing work back and report the exact result.

---

## 8. Known gaps and risks

- GUI and launcher never run on the real target (Windows + NVIDIA GPU). First real run may
  reveal font, DPI, path, encoding or process-kill issues.
- `hf_token` is stored in plain text in `config/config.toml` (gitignored). Windows Credential
  Manager via `keyring` was discussed but not implemented.
- `WhisperBlocks.exe` is unsigned, so SmartScreen or antivirus may warn. `run-gui.bat` is the
  fallback.
- No installer for a PC without Python; the GUI depends on the existing `.venv`.
- Only NVIDIA CUDA or CPU; AMD/Intel GPUs are not supported by the stack.
- Speaker labels are per file (`SPEAKER_00` in two files may be different people).

---

## 9. Possible next steps (ideas, not commitments – confirm with the maintainer)

1. First real Windows run of the GUI: fix whatever it finds, then merge `feature/gui`.
2. Store the HF token in Windows Credential Manager (`keyring`) instead of plain TOML.
3. Settings profiles (for example "Lecture UA", "Interview with diarization").
4. Windows notification when a batch finishes.
5. First-run wizard (venv, FFmpeg, GPU and VRAM check with fix hints).
6. More built-in prompt languages (for example Polish).
7. Optional installer (PyInstaller onedir + Inno Setup) for PCs without Python; expect ~4-5 GB
   compressed because of torch + CUDA.
