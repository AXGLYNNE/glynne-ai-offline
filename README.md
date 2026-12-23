<p align="center">
  <a href="https://axglynne.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="./assets/glynne-logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="./assets/glynne-logo-light.svg" />
      <img src="./assets/glynne-logo-dark.svg" alt="AXGLYNNE Logo" width="110" />
    </picture>
  </a>
</p>

<h1 align="center">glynne-ai-offline</h1>

<p align="center">
  <strong>Private, Zero-Internet Local AI in One Command (&le;30% RAM/VRAM)</strong><br />
  Engineered by <a href="https://axglynne.com">AXGLYNNE (GLYNNE S.A.S.)</a> · Sovereign AI Infrastructure<br />
  Powered by <a href="https://pypi.org/project/glynne-ax-fit/"><strong>glynne-ax-fit</strong></a> · <a href="https://axglynne.com/Librarymodel"><strong>Open-Weights Library</strong></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/glynne-ai-offline/"><img src="https://img.shields.io/pypi/v/glynne-ai-offline?color=06b6d4&label=PyPI" alt="PyPI Version" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-18181b.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3b82f6.svg" alt="Python 3.9+" />
  <img src="https://img.shields.io/badge/Offline-100%25%20Local-22c55e.svg" alt="100% Offline" />
  <a href="https://huggingface.co/AXGLYNNE-AI"><img src="https://img.shields.io/badge/Hugging%20Face-AXGLYNNE--AI-FFD21E.svg" alt="Hugging Face" /></a>
</p>

<p align="center">
  <img src="./assets/demo.gif" alt="glynne-ai-offline terminal demo" width="760" />
</p>

<p align="center">
  <strong>30-Second Quickstart:</strong> <code>pipx install glynne-ai-offline &amp;&amp; glynne-ai</code> &nbsp;·&nbsp; If you love private local AI, please <strong>⭐ Star this repo!</strong>
</p>

---

## Why `glynne-ai-offline`?

Running AI on your own computer shouldn't require configuring servers, guessing `.gguf` quantizations, or freezing your laptop by eating 95% of your RAM.

`glynne-ai-offline` gives anyone—on **macOS, Windows, or Linux**—a truly private, zero-internet AI assistant in **one command**:
- **Zero Guesswork (`<= 30%` Memory Budget):** Uses [`glynne-ax-fit`](https://pypi.org/project/glynne-ax-fit/) under the hood to audit your CPU, RAM, and GPU/VRAM, letting you pick the fastest open-weights model that leaves **70%+ of your machine free** for your daily work.
- **Zero Prior Setup:** If you don't have `Ollama` or `llama.cpp` installed, it automatically downloads the official precompiled runtime and verifies the `.gguf` weights (`GGUF` header check + auto-resume).
- **100% Offline Forever After:** Once configured, turn off your Wi-Fi. Every `glynne-ai` launch starts your local AI instantly with **zero cloud calls, zero subscriptions, and zero telemetry**.
- **Graph Memory + Code Mode:** Organizes durable facts into atomic Markdown nodes (`~/.glynne/memory/nodes/*.md`) linked in `graph.json` with an auto-generated Mermaid diagram (`MEMORY_MAP.md`) and an AST-sandboxed Python Code Mode (`--mcp`).

---

## Architecture & Pipeline

| Stage | Capability | Technical Details |
| :--- | :--- | :--- |
| **01 // Hardware Fit** | `<= 30%` Smart Budget | Audits CPU, SIMD (`NEON`, `AVX2`), RAM, and GPU (`Metal`, `CUDA`, `ROCm`, `Vulkan`) via `glynne-ax-fit` and lets you pick the best model that won't slow down your PC. |
| **02 // Auto-Runtime** | Zero-Dependency Setup | Uses your existing `Ollama` / `llama.cpp` or automatically downloads and verifies the official `llama.cpp` binary + `.gguf` weights with Hugging Face CDN fallback. |
| **03 // Graph + Code Mode** | Fast Local Memory | Hot Path (`< 5 ms`) injects only relevant `.md` nodes into context; Background Path consolidates and prunes obsolete nodes (`mem.prune()`) without adding chat latency. |
| **04 // Device & Clean Exit** | Native Tools & `--uninstall` | Supports native multi-OS file/app actions (`mkdir`, `open`, `read_file`, `write_file`, `run` with confirmation) and full disk cleanup via `--purge` / `--uninstall`. |

---

## Quick Installation

```bash
pipx install glynne-ai-offline
```

> **Need `pipx`?**
> - **macOS:** `brew install pipx && pipx ensurepath && source ~/.zshrc`
> - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y pipx && pipx ensurepath`
> - **Windows (PowerShell):** `python -m pip install --user pipx && python -m pipx ensurepath`

Or install directly with `pip` (Python 3.9+):

```bash
pip install glynne-ai-offline
```

---

## One-Command Execution

Run `glynne-ai` (or `glynne-ai-offline`):

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│                                                                              │
│  ┏━━━━━━━━━┓   GLYNNE AI-OFFLINE v0.1.0                                      │
│  ┃  G L Y  ┃   ● Qwen 2.5 Coder 3B (Q8_0 · 21.7% mem · VRAM)                 │
│  ┃  N N E  ┃   100% Offline  ·  Grafo: 3 nodos / 2 enlaces                   │
│  ┗━━━━━━━━━┛   /mem  ·  /prune  ·  /code <py>  ·  /reset  ·  /exit           │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯

                                                      ╭─────────────────── Tú ─╮
                                                      │  Hola, soy Alexander   │
                                                      ╰────────────────────────╯
╭─ ● GLYNNE ─────────────────────────────────────────────╮
│  Hola Alexander, ¿en qué puedo ayudarte hoy?           │
╰────────────────────────────────────────────────────────╯

╭─ Mensaje (Enter para enviar · /mem · /reset · /exit)
│ › _
╰──────────────────────────────────────────────────────────────────────────────
```

---

## CLI Command Reference

| Command | Description |
| :--- | :--- |
| `glynne-ai` / `glynne-ai-offline` | Runs guided setup on first launch; opens your 100% offline AI chat on every run after. |
| `glynne-ai --setup` | Re-scans your hardware and lets you pick or switch to another model. |
| `glynne-ai --lang en` | Displays hardware evaluation tables in English (`es` or `en`). |
| `glynne-ai --mem-map` | Prints graph memory statistics and the auto-generated Mermaid `MEMORY_MAP.md`. |
| `glynne-ai --mcp` | Starts the offline `stdio` MCP server exposing the `run_memory_code` Code Mode tool. |
| `glynne-ai --status` | Outputs the active local profile (`~/.glynne/profile.json`) as JSON. |
| `glynne-ai --purge -y` | Removes downloaded `.gguf` weights, binaries, memory, and Ollama `glynne-local` layer. |
| `glynne-ai --uninstall -y` | Purges all downloaded files and uninstalls `glynne-ai-offline` cleanly. |

---

## AXGLYNNE Enterprise Ecosystem

- **Official Platform:** https://axglynne.com
- **AX-FIT Hardware Evaluator:** https://axglynne.com/AXfit_hardware_evaluator
- **Open-Weights GGUF Library:** https://axglynne.com/Librarymodel
- **AI Models Directory & Benchmarks:** https://axglynne.com/ia_vailable
- **Unified API Gateway:** https://axglynne.com/models_provider
- **QLoRA Fine-Tuning Studio:** https://axglynne.com/TrainModel
- **PyPI (`glynne-ax-fit`):** https://pypi.org/project/glynne-ax-fit/
- **PyPI (`glynne-ai-offline`):** https://pypi.org/project/glynne-ai-offline/
- **Hugging Face:** https://huggingface.co/AXGLYNNE-AI
- **Crunchbase:** https://www.crunchbase.com/organization/axglynne
- **Clutch:** https://clutch.co/profile/axglynne
- **LinkedIn:** https://www.linkedin.com/company/axglynne/

## License

Released under the **MIT License** by **GLYNNE S.A.S. (AXGLYNNE)**. See [LICENSE](./LICENSE).
