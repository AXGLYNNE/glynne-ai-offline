"""
Cliente de chat minimalista en terminal sobre llama-server / Ollama local.
Incluye branding GLYNNE, Hot Path (<5 ms) sobre grafo .md, consolidación en
background con Code Mode y acciones nativas del dispositivo.
"""

import json
import re
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import requests
from rich import box
from rich.align import Align
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .device_tools import DEVICE_ACTIONS_PROMPT, execute_device_action, parse_device_calls
from .memory import MemoryGraphSDK, execute_code_mode
from .runtime import LocalProfile, build_optimized_llama_args

console = Console()
_CONSOLIDATE_LOCK = threading.Lock()

GLYNNE_LOGO = (
    "[bold white]┏━━━━━━━━━┓[/bold white]\n"
    "[bold white]┃  G L Y  ┃[/bold white]\n"
    "[bold white]┃  N N E  ┃[/bold white]\n"
    "[bold white]┗━━━━━━━━━┛[/bold white]"
)


def wait_for_server(base_url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for path in ("/health", "/"):
            try:
                r = requests.get(f"{base_url}{path}", timeout=1.5)
                if r.status_code == 200:
                    return True
            except Exception:
                pass
        time.sleep(0.4)
    return False


def start_llama_server_process(profile: LocalProfile, port: int = 8089) -> subprocess.Popen:
    cmd = build_optimized_llama_args(profile, port=port)
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _deterministic_memory_capture(user_msg: str, mem: MemoryGraphSDK) -> None:
    """Captura instantánea (<1 ms) de hechos personales explícitos del usuario en Code Mode."""
    m = re.search(
        r"\b(?:soy|me llamo|mi nombre es)\s+([A-ZÁÉÍÓÚÑa-záéíóúñ]{2,25})\b",
        user_msg.strip(),
        re.IGNORECASE,
    )
    if m:
        name = m.group(1).strip().capitalize()
        if name.lower() not in ("un", "una", "el", "la", "de", "tu", "aqui", "aquí", "como", "quien"):
            mem.upsert(
                "usuario-identidad",
                "usuario",
                f"El usuario se llama {name}.",
                tags=["nombre", "identidad", "usuario", "llamo", name.lower()],
            )


def _extract_python_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def _background_consolidate(
    upstream: str,
    model_name: str,
    user_msg: str,
    assistant_msg: str,
    mem: MemoryGraphSDK,
) -> None:
    """
    Background Path (asíncrono, 0 ms de latencia percibida):
    Usa un lock no bloqueante y omite mensajes triviales (< 5 palabras)
    para no competir con la respuesta activa del usuario.
    """
    if len(user_msg.split()) < 5:
        return
    if not _CONSOLIDATE_LOCK.acquire(blocking=False):
        return

    prompt = (
        "Extract durable facts, preferences, or project decisions from this exchange as Python Code Mode.\n"
        "Use ONLY `mem.upsert(node_id, category, content, tags=[], links=[])` or `mem.prune()`.\n"
        "If nothing worth saving (e.g. a greeting), reply ONLY `NONE`.\n\n"
        f"User: {user_msg[:400]}\n"
        f"Assistant: {assistant_msg[:500]}\n"
    )
    try:
        resp = requests.post(
            f"{upstream}/v1/chat/completions",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 220,
            },
            timeout=25,
        )
        if resp.status_code != 200:
            return
        raw = (resp.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if not cleaned or "NONE" in cleaned.upper()[:20]:
            return
        code = _extract_python_block(cleaned)
        if "mem." in code:
            execute_code_mode(code, sdk=mem)
    except Exception:
        pass
    finally:
        _CONSOLIDATE_LOCK.release()


def run_terminal_chat_over_server(
    profile: LocalProfile,
    llama_port: int = 8089,
    upstream_override: Optional[str] = None,
    ollama_model_name: Optional[str] = None,
) -> int:
    """Chat interactivo en terminal con Hot Path (<5 ms) + Background Code Mode 100% offline."""
    proc = None
    if upstream_override:
        upstream = upstream_override
        model_id_for_api = ollama_model_name or "glynne-local"
    else:
        proc = start_llama_server_process(profile, port=llama_port)
        upstream = f"http://127.0.0.1:{llama_port}"
        model_id_for_api = profile.model_name

    mem = MemoryGraphSDK()
    with console.status(f"[dim]Iniciando motor local ({profile.model_name})...[/dim]", spinner="dots"):
        ready = wait_for_server(upstream, timeout=45.0)
    if not ready:
        if proc:
            proc.terminate()
        console.print("[white]No se pudo iniciar el motor local.[/white]")
        return 1

    st = mem.stats()
    header_grid = Table.grid(padding=(0, 3))
    header_grid.add_column(no_wrap=True)
    header_grid.add_column()
    info_block = (
        f"[bold white]GLYNNE[/bold white] [dim]AI-OFFLINE v{__version__}[/dim]\n"
        f"[green]●[/green] [white]{profile.model_name}[/white] [dim]({profile.quant} · {profile.mem_usage_pct:.1f}% mem · {profile.run_mode})[/dim]\n"
        f"[dim]100% Offline  ·  Grafo: {st['nodes']} nodos / {st['edges']} enlaces[/dim]\n"
        f"[dim]/mem  ·  /prune  ·  /code <py>  ·  /reset  ·  /exit[/dim]"
    )
    header_grid.add_row(GLYNNE_LOGO, info_block)
    console.print(Panel(header_grid, box=box.ROUNDED, border_style="bright_black", padding=(1, 2)))
    console.print()
    base_system = (
        "Eres un asistente de IA local (GLYNNE AX-LOCAL) corriendo en la PC del usuario. "
        "Responde siempre en español claro y natural si te hablan en español. "
        "Sé directo y honesto. Si hay datos en 'Memoria local relevante', úsalos con precisión."
        + DEVICE_ACTIONS_PROMPT
    )
    history: List[Dict[str, str]] = []

    try:
        while True:
            try:
                bar_w = max(40, console.width - 2)
                console.print(f"[bright_black]╭─[/bright_black] [dim]Mensaje (Enter para enviar · /mem · /reset · /exit)[/dim]")
                user_msg = console.input("[bright_black]│[/bright_black] [green]›[/green] ").strip()
                console.print(f"[bright_black]╰{'─' * bar_w}[/bright_black]")
            except (EOFError, KeyboardInterrupt):
                break
            if not user_msg:
                continue
            if user_msg.lower() in ("/exit", "/quit", "exit"):
                break
            if user_msg.lower() == "/reset":
                history = []
                console.print("[dim]  Historial de ventana limpiado (memoria en grafo conservada).[/dim]\n")
                continue
            if user_msg.lower() == "/mem":
                console.print(Panel(json.dumps(mem.stats(), indent=2), title="[dim]Memoria[/dim]", border_style="bright_black"))
                continue
            if user_msg.lower() == "/prune":
                console.print(Panel(json.dumps(mem.prune(), indent=2), title="[dim]Auto-Poda[/dim]", border_style="bright_black"))
                continue
            if user_msg.startswith("/code "):
                res = execute_code_mode(user_msg[6:], sdk=mem)
                console.print(Panel(json.dumps(res, indent=2, ensure_ascii=False), title="[dim]Code Mode[/dim]", border_style="bright_black"))
                continue

            # Mostrar burbuja del usuario alineada a la derecha
            max_bubble_w = max(36, int(console.width * 0.72))
            user_panel = Panel(
                user_msg,
                title="[bold white]Tú[/bold white]",
                title_align="right",
                box=box.ROUNDED,
                border_style="bright_black",
                padding=(0, 2),
                width=min(max_bubble_w, max(16, len(user_msg) + 6)),
            )
            console.print(Align.right(user_panel))

            # Captura determinista instantánea + Hot Path (< 5 ms)
            _deterministic_memory_capture(user_msg, mem)
            recalled = mem.query(user_msg, hops=1, limit=3)
            sys_prompt = base_system
            if recalled:
                mem_ctx = "\n".join(f"[{r['id']} ({r['category']})]: {r['content']}" for r in recalled)
                sys_prompt += f"\n\nMemoria local relevante:\n{mem_ctx}"

            window = history[-8:]
            messages_payload = [{"role": "system", "content": sys_prompt}] + window + [
                {"role": "user", "content": user_msg}
            ]

            with console.status("[dim]  Generando...[/dim]", spinner="dots"):
                resp = requests.post(
                    f"{upstream}/v1/chat/completions",
                    json={
                        "model": model_id_for_api,
                        "messages": messages_payload,
                        "temperature": 0.25,
                        "max_tokens": 512,
                    },
                    timeout=180,
                )
                resp.raise_for_status()
                msg_obj = (resp.json().get("choices") or [{}])[0].get("message") or {}
                raw_reply = msg_obj.get("content") or msg_obj.get("reasoning") or ""
                reply = re.sub(r"<think>.*?</think>", "", raw_reply, flags=re.DOTALL).strip()

            clean_reply, device_calls = parse_device_calls(reply)

            def _confirm_shell(cmd_str: str) -> bool:
                ans = console.input(f"[dim]¿Ejecutar comando `[white]{cmd_str}[/white]`? [s/N]: [/dim]").strip().lower()
                return ans in ("s", "si", "sí", "y", "yes")

            action_summaries: List[str] = []
            for dc in device_calls:
                res = execute_device_action(dc["name"], dc["args"], confirm_cb=_confirm_shell)
                console.print(
                    Panel(
                        json.dumps(res, indent=2, ensure_ascii=False),
                        title=f"[green]●[/green] [dim]Acción: {dc['name']}[/dim]",
                        title_align="left",
                        box=box.ROUNDED,
                        border_style="bright_black",
                        padding=(0, 2),
                    )
                )
                action_summaries.append(f"{dc['name']}: {json.dumps(res, ensure_ascii=False)}")

            final_reply = clean_reply
            history_reply = clean_reply
            if not final_reply and action_summaries:
                final_reply = "Listo:\n" + "\n".join(f"- {s}" for s in action_summaries)
                history_reply = "Listo, acción ejecutada correctamente: " + "; ".join(action_summaries)
            elif not final_reply:
                final_reply = raw_reply.strip() or "(Sin respuesta del modelo — prueba `/reset` o `--setup`)."
                history_reply = final_reply

            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": history_reply})

            ai_panel = Panel(
                Markdown(final_reply),
                title="[green]●[/green] [bold white]GLYNNE[/bold white]",
                title_align="left",
                box=box.ROUNDED,
                border_style="bright_black",
                padding=(0, 2),
                width=max(40, int(console.width * 0.78)),
            )
            console.print(Align.left(ai_panel))
            console.print()

            threading.Thread(
                target=_background_consolidate,
                args=(upstream, model_id_for_api, user_msg, final_reply, mem),
                daemon=True,
            ).start()
    finally:
        if proc:
            proc.terminate()
    return 0
