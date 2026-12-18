"""
Herramientas nativas multi-OS de control de dispositivo para glynne-local y MCP.
Permite crear carpetas/archivos, leer/listar, abrir apps/Finder y ejecutar comandos
con confirmación segura del usuario.
"""

import json
import os
import platform
import re
import subprocess
from typing import Any, Callable, Dict, List, Optional, Tuple


def _resolve_path(raw_path: str) -> str:
    cleaned = raw_path.strip().strip('"').strip("'")
    return os.path.abspath(os.path.expanduser(cleaned))


def tool_mkdir(path: str) -> Dict[str, Any]:
    target = _resolve_path(path)
    os.makedirs(target, exist_ok=True)
    return {"ok": True, "action": "mkdir", "path": target}


def tool_list_dir(path: str = ".") -> Dict[str, Any]:
    target = _resolve_path(path)
    if not os.path.isdir(target):
        return {"ok": False, "error": f"No existe el directorio: {target}"}
    entries = sorted(os.listdir(target))[:60]
    return {"ok": True, "action": "list_dir", "path": target, "entries": entries}


_SENSITIVE_MARKERS = ("/.ssh", "/.aws", "/.gnupg", "\\.ssh", "\\.aws", "/etc/", "/system/", "c:\\windows")


def is_sensitive_path(resolved_path: str) -> bool:
    low = resolved_path.lower()
    if any(marker in low for marker in _SENSITIVE_MARKERS):
        return True
    base = os.path.basename(low)
    return base == ".env" or base.startswith(".env.")


def tool_read_file(path: str, confirm_cb: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    target = _resolve_path(path)
    if is_sensitive_path(target) and confirm_cb is not None:
        if not confirm_cb(f"leer ruta sensible: {target}"):
            return {"ok": False, "cancelled": True, "error": "Lectura de ruta sensible cancelada por el usuario."}
    if not os.path.isfile(target):
        return {"ok": False, "error": f"No existe el archivo: {target}"}
    with open(target, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read(8000)
    return {"ok": True, "action": "read_file", "path": target, "content": content}


def tool_write_file(path: str, content: str, confirm_cb: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    target = _resolve_path(path)
    if is_sensitive_path(target) and confirm_cb is not None:
        if not confirm_cb(f"escribir en ruta sensible: {target}"):
            return {"ok": False, "cancelled": True, "error": "Escritura en ruta sensible cancelada por el usuario."}
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.write(content)
    return {"ok": True, "action": "write_file", "path": target, "bytes": len(content.encode("utf-8"))}


def tool_open(target: str = ".") -> Dict[str, Any]:
    """Abre Finder/Explorador, una carpeta, archivo o aplicación según el SO."""
    sys_name = platform.system()
    t = target.strip()
    is_app = sys_name == "Darwin" and t.lower() in ("finder", "terminal", "safari", "notes")
    resolved = t if is_app else _resolve_path(t)

    if not is_app and not os.path.exists(resolved):
        return {"ok": False, "error": f"No existe la ruta: {resolved}"}

    try:
        if sys_name == "Darwin":
            cmd = ["open", "-a", t.capitalize()] if is_app else ["open", resolved]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys_name == "Windows":
            if t.lower() in ("explorer", "finder"):
                subprocess.Popen(["explorer"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.startfile(resolved)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", resolved], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"ok": True, "action": "open", "target": resolved}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def tool_run_shell(command: str, confirm_cb: Optional[Callable[[str], bool]] = None) -> Dict[str, Any]:
    """Ejecuta un comando de terminal previa confirmación del usuario."""
    if confirm_cb is not None and not confirm_cb(command):
        return {"ok": False, "cancelled": True, "error": "Ejecución cancelada por el usuario."}
    try:
        res = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "ok": res.returncode == 0,
            "action": "run",
            "returncode": res.returncode,
            "stdout": (res.stdout or "")[:2000],
            "stderr": (res.stderr or "")[:1000],
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def execute_device_action(
    name: str,
    args: Dict[str, Any],
    confirm_cb: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    act = name.strip().lower()
    if act == "mkdir":
        return tool_mkdir(str(args.get("path", "")))
    if act in ("list_dir", "ls"):
        return tool_list_dir(str(args.get("path", ".")))
    if act in ("read_file", "read"):
        return tool_read_file(str(args.get("path", "")), confirm_cb=confirm_cb)
    if act in ("write_file", "write"):
        return tool_write_file(str(args.get("path", "")), str(args.get("content", "")), confirm_cb=confirm_cb)
    if act == "open":
        return tool_open(str(args.get("target", args.get("path", "."))))
    if act in ("run", "bash", "shell"):
        return tool_run_shell(str(args.get("command", "")), confirm_cb=confirm_cb)
    return {"ok": False, "error": f"Acción desconocida: {name}"}


def parse_device_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Extrae bloques `<action>{"name": ..., "args": ...}</action>`, `<tool_call>...</tool_call>`,
    o líneas `mkdir: {"path": ...}` si el modelo las emite sin etiquetas XML.
    """
    calls: List[Dict[str, Any]] = []
    remaining = text
    pattern = r"<(?:action|tool_call)>\s*(\{.*?\})\s*</(?:action|tool_call)>"
    for match in re.finditer(pattern, text, re.DOTALL):
        try:
            obj = json.loads(match.group(1))
            name = str(obj.get("name", obj.get("action", ""))).strip()
            args = obj.get("args", obj.get("arguments", obj.get("input", {})))
            if isinstance(args, str):
                args = json.loads(args)
            if name and isinstance(args, dict):
                calls.append({"name": name, "args": args})
                remaining = remaining.replace(match.group(0), "")
        except Exception:
            continue

    # Fallback: líneas tipo `mkdir: {"path": "..."}` si el modelo omitió <action>
    if not calls:
        line_pat = r"(?:^|\n)\s*[•\-*]?\s*(mkdir|list_dir|ls|read_file|write_file|open|run|bash)\s*:\s*(\{[^\n]+\})"
        for match in re.finditer(line_pat, text, re.IGNORECASE):
            try:
                name = match.group(1).strip()
                args = json.loads(match.group(2))
                if isinstance(args, dict):
                    calls.append({"name": name, "args": args})
                    remaining = remaining.replace(match.group(0), "")
            except Exception:
                continue

    return remaining.strip(), calls


DEVICE_ACTIONS_PROMPT = (
    "\nHerramientas nativas del PC (úsalas SOLO cuando el usuario pida una acción en su dispositivo):\n"
    "Emite exactamente un bloque XML:\n"
    '<action>{"name": "mkdir|list_dir|read_file|write_file|open|run", "args": {...}}</action>\n'
    "- mkdir: {\"path\": \"~/Desktop/carpeta\"}\n"
    "- list_dir: {\"path\": \".\"}\n"
    "- read_file: {\"path\": \"archivo.py\"}\n"
    "- write_file: {\"path\": \"archivo.py\", \"content\": \"...\"}\n"
    "- open: {\"target\": \"Finder\" | \"~/Desktop\"}\n"
    "- run: {\"command\": \"ls -la\"}\n"
    "Para saludos o preguntas normales, responde directo en texto sin <action>.\n"
)
