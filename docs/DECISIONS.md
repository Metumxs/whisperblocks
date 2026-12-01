# Decision log

Why WhisperBlocks is built the way it is. Newest last. Add an entry for every non-obvious
choice, with the date, the decision and the reason. Do not reverse a decision without
discussing it with the maintainer first.

---

## Pipeline and environment (before 2026-11-16)

- **WhisperX instead of plain faster-whisper.** It adds batched decoding, forced alignment and
  pyannote diarization on top of faster-whisper. Pinned to `whisperx==3.8.6`.
- **Python 3.12 only.** The supported runtime for the pinned WhisperX/PyTorch stack.
  `install.bat` rejects a `.venv` with another major.minor version but never deletes it.
- **CUDA torch installed first, from the PyTorch index.** PyPI ships CPU-only torch on
  Windows, which silently gives a GPU-less environment. `torch==2.8.0` and `torchaudio==2.8.0`
  from `cu128` (alternative `cu126`), then `requirements/requirements.txt`, which has no torch.
- **nvidia cuBLAS/cuDNN pip wheels** (Windows only) so no system CUDA Toolkit is needed;
  `transcript.py` registers their DLL folders via `os.add_dll_directory()`.
- **Config in TOML, seeded from a tracked template.** `config/config.toml` is gitignored
  because it can contain the HF token; the first run copies the example and exits.
- **Safe by default.** Existing outputs skip the whole source unless `--overwrite`; writes are
  atomic per file; `--dry-run` and `--check-config` never load models.
- **Lazy ML imports** so validation, preflight and tests run without torch/WhisperX.
- **Model name in output file names** so runs with different models can be compared.
- **No LLM API integration.** Blocks files are meant to be pasted into an LLM by hand.

## Desktop GUI (2026-11-16 to 2026-11-17)

Context: the maintainer asked for a convenient GUI exe with drop-downs, token field, file
browser starting in `input/`, a tidy high-quality UX, and a prompt library where the three
system prompts cannot be deleted. Their `.venv` is ~9.5 GB (torch ~6.9 GB, nvidia ~1.9 GB).

- **Thin launcher over the existing `.venv`, not a bundled exe.** Packing torch + CUDA into a
  PyInstaller exe would be several GB, slow to start (onefile unpacks to temp) and more likely
  to trigger antivirus false positives. A full installer remains a possible later option.
- **Launcher written in C (~49 KB, MinGW-w64)** instead of a PyInstaller stub: tiny, no Python
  inside, no network or registry code, fewer false positives. `run-gui.bat` does the same job
  as a fallback.
- **PySide6 (Qt) over Tkinter/CustomTkinter** for reliable lists, drag and drop, processes and
  theming. `PySide6-Essentials` keeps the download to about a third of full PySide6.
- **GUI runs `transcript.py` as a child process (QProcess)** instead of importing WhisperX:
  the window never freezes, Cancel can kill the process tree, a CUDA crash cannot take the
  window down, and the console workflow and its tests stay unchanged.
- **One config for both front ends.** The GUI edits `config/config.toml` through `tomlkit`
  (keeps comments; `tomllib` is read-only), writes atomically and keeps a one-time
  `config.toml.bak`, so `run.bat` sees exactly the same settings.
- **Progress via `@@WB {json}` lines only when `WHISPERBLOCKS_EVENTS=1`.** Console output is
  unchanged. WhisperX 3.8.6 exposes `progress_callback`, so real percentages are shown.
- **Prompts:** three built-ins (uk/en/ru) are locked in `src/gui/prompts.py` (duplicate to
  edit); user prompts live in `config/prompts.toml` so updates never overwrite them. The prompt
  follows the audio language and a mismatch shows a warning.
- **GUI packages are separate** (`requirements/requirements-gui.txt`) and installed on demand by
  the launcher; `install.bat` was deliberately left untouched.
- **Qt-free logic modules** (`paths`, `config_store`, `prompts`, `events`, `i18n`, `catalog`)
  so the offline suite can test them without PySide6.
- **UI in Ukrainian and English, light/dark theme**, stored in `config/gui-state.ini`.
- **`WhisperBlocks.exe` is tracked in the repository** for convenience; it can be ignored and
  rebuilt with `launcher/build.sh` if a binary in git is unwanted.

## Agent handoff (2026-12-01)

- **`AGENTS.md` is the single vendor-neutral source of agent context.** `CLAUDE.md` and
  `GEMINI.md` only point to it, so there is one file to keep up to date.
