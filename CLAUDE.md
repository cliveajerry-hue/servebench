Working notes for Claude Code in this repo. What the project is, its method and its results are in README.md.

## Working rules

- Windows 11 with Smart App Control: always use the .venv Python and run tools as python -m. If a downloaded .exe is blocked, stop and tell Clive, don't try to get around it.
- Smart App Control blocks the Windows llama.cpp build, so the engine and all timed runs use WSL2 (Ubuntu 26.04), with the Linux venv at ~/servebench-venv and models in ~/models. pytest and ruff live in ~/servebench-venv, not the Windows .venv. Code stays in this Windows repo. Run timed scripts from /mnt/c/Users/clive/servebench with ~/servebench-venv/bin/python -m.
- Commits authored by Clive only. No Claude co-author lines.
- Never commit model files, large outputs or secrets.
- Never use the locked test set or final workloads for picking settings. Every README number must come from a committed results file. Record hardware with every result.
- The final run is done. Never edit results/final*.json, results/frozen.json or results/frozen.sha256.
- Every README number must have a matching entry in results/facts.json.
- Plain, simple language. No em dashes or semicolons.
- End every reply with a status line: "✅ DONE", "⏳ STILL RUNNING" or "⏸️ PAUSED", plus what to send back.
- Clive copies and pastes the full output back to the planning chat himself. No export files.
