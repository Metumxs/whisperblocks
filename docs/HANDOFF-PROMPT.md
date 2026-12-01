# Handoff prompt for a new AI agent

Copy one of the prompts below into the new agent (Gemini, Codex, Cursor, Claude, etc.) after
giving it access to the project folder. Replace the last line with the actual task, or leave it
as is to get an analysis first.

---

## Українською

```text
Ти підключаєшся до мого проєкту WhisperBlocks (локальна транскрипція аудіо/відео на WhisperX
для Windows + NVIDIA, консоль і десктопний GUI на PySide6). У тебе є доступ до папки проєкту.

1. Спершу прочитай AGENTS.md у корені, потім docs/DECISIONS.md. За потреби деталей:
   docs/README.md (інструкція користувача) і docs/SETUP-NOTES.txt (встановлення й відновлення).
2. Пройдись по коду (src/, tests/, launcher/) і звір документацію з кодом. Якщо щось
   розходиться, скажи мені, а не вигадуй.
3. Якщо можеш виконувати команди, запусти офлайн-тести:
   python -m unittest discover -s tests -v
   і повідом точний результат. Нічого не встановлюй глобально і не завантажуй моделі.
4. Дай мені коротке бачення українською: що це за проєкт, як він влаштований, у якому він
   стані, які ризики й прогалини ти бачиш, і що пропонуєш робити далі (за пріоритетом).
5. Дотримуйся правил з AGENTS.md, зокрема:
   - не відкривай і не показуй config/config.toml (там може бути секретний токен);
   - нічого не видаляй і не переміщуй з моїх даних (.venv, input/, output/, конфіги);
   - код, коментарі й коміти лише англійською;
   - у текстах не використовуй довге тире (em dash), лише коротке з пробілами (–);
   - перед незворотними діями питай мене.
6. Після роботи онови AGENTS.md (статус, наступні кроки) і docs/DECISIONS.md, якщо ухвалив
   неочевидне рішення.

Поки що нічого не змінюй: спершу покажи аналіз і план, і дочекайся мого підтвердження.
```

---

## English

```text
You are joining my project WhisperBlocks (local WhisperX audio/video transcription for
Windows + NVIDIA, with a console workflow and a PySide6 desktop GUI). You have access to the
project folder.

1. Read AGENTS.md in the root first, then docs/DECISIONS.md. For details see docs/README.md
   (user guide) and docs/SETUP-NOTES.txt (setup and recovery).
2. Go through the code (src/, tests/, launcher/) and check the docs against it. Report any
   mismatch instead of guessing.
3. If you can run commands, run the offline tests:
   python -m unittest discover -s tests -v
   and report the exact result. Do not install anything globally or download models.
4. Give me a short overview in Ukrainian: what the project is, how it is built, its current
   state, risks and gaps you see, and what you suggest doing next, by priority.
5. Follow the rules in AGENTS.md, in particular:
   - do not open or print config/config.toml (it may contain a secret token);
   - do not delete or move my data (.venv, input/, output/, configs);
   - code, comments and commits in English only;
   - never use the em dash in text, use a spaced en dash ( – ) instead;
   - ask me before anything irreversible.
6. When you finish, update AGENTS.md (status, next steps) and docs/DECISIONS.md if you made a
   non-obvious decision.

Do not change anything yet: show the analysis and a plan first and wait for my confirmation.
```
