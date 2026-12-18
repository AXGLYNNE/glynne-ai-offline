"""
Gestor de estado local (~/.glynne/), descarga de binario llama.cpp precompilado
(si el equipo no tiene runtime) y ejecución optimizada offline.
"""

import json
import os
import platform
import shutil
import stat
import subprocess
import tarfile
import zipfile
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import requests

from glynne_ax_fit.cli import _download_file
from glynne_ax_fit.engine import ModelEvaluation
from glynne_ax_fit.hardware import HardwareProfile

GLYNNE_HOME = os.path.expanduser(os.environ.get("GLYNNE_LOCAL_HOME", "~/.glynne"))
MODELS_DIR = os.path.join(GLYNNE_HOME, "models")
BIN_DIR = os.path.join(GLYNNE_HOME, "bin")
PROFILE_PATH = os.path.join(GLYNNE_HOME, "profile.json")

LLAMA_CPP_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"


@dataclass
class LocalProfile:
    model_id: str
    model_name: str
    filename: str
    model_path: str
    quant: str
    mem_usage_pct: float
    run_mode: str
    context_tokens: int
    ngl: int
    threads: int
    runtime_bin: str
    runtime_kind: str  # "llama-cli" | "llama-server" | "ollama"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LocalProfile":
        return cls(**data)


def load_saved_profile() -> Optional[LocalProfile]:
    if not os.path.isfile(PROFILE_PATH):
        return None
    try:
        with open(PROFILE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        prof = LocalProfile.from_dict(data)
        if os.path.isfile(prof.model_path) and (prof.runtime_kind == "ollama" or shutil.which(prof.runtime_bin) or os.path.isfile(prof.runtime_bin)):
            return prof
    except Exception:
        pass
    return None


def save_profile(profile: LocalProfile) -> None:
    os.makedirs(GLYNNE_HOME, exist_ok=True)
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile.to_dict(), f, indent=2, ensure_ascii=False)


def _find_existing_llama_binaries() -> Tuple[Optional[str], Optional[str]]:
    cli = shutil.which("llama-cli") or _find_in_bin_dir("llama-cli")
    srv = shutil.which("llama-server") or _find_in_bin_dir("llama-server")
    return cli, srv


def _find_in_bin_dir(name: str) -> Optional[str]:
    if not os.path.isdir(BIN_DIR):
        return None
    target = f"{name}.exe" if platform.system() == "Windows" else name
    for root, _, files in os.walk(BIN_DIR):
        if target in files:
            full = os.path.join(root, target)
            if platform.system() != "Windows":
                os.chmod(full, os.stat(full).st_mode | stat.S_IEXEC)
            return full
    return None


def _safe_extract_zip(archive_path: str, dest_dir: str) -> None:
    base = os.path.abspath(dest_dir)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            target = os.path.abspath(os.path.join(base, member.filename))
            if not (target == base or target.startswith(base + os.sep)):
                raise RuntimeError(f"Ruta insegura en archivo zip: {member.filename}")
        zf.extractall(base)


def _safe_extract_tar(archive_path: str, dest_dir: str) -> None:
    base = os.path.abspath(dest_dir)
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            target = os.path.abspath(os.path.join(base, member.name))
            if not (target == base or target.startswith(base + os.sep)):
                raise RuntimeError(f"Ruta insegura en archivo tar: {member.name}")
        tf.extractall(base)


def verify_gguf_header(path: str) -> bool:
    """Verifica que el archivo descargado comience con la firma mágica GGUF."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def _pick_llama_asset(assets: List[Dict[str, Any]], hw: HardwareProfile) -> Optional[Dict[str, Any]]:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()

    for asset in assets:
        name = str(asset.get("name", "")).lower()
        if not (name.endswith(".zip") or name.endswith(".tar.gz")):
            continue
        if sys_name == "darwin":
            if "macos" in name and (("arm64" in name and "arm64" in arch) or ("x64" in name and "x86" in arch)):
                return asset
        elif sys_name == "windows":
            if "win" in name:
                if hw.primary_backend == "cuda" and "cuda" in name:
                    return asset
                if hw.primary_backend == "vulkan" and "vulkan" in name:
                    return asset
                if "cpu" in name and "x64" in name:
                    return asset
        elif sys_name == "linux":
            if "ubuntu" in name or "linux" in name:
                if hw.primary_backend == "vulkan" and "vulkan" in name:
                    return asset
                if "x64" in name and ("x86_64" in arch or "amd64" in arch):
                    return asset
    return None


def ensure_llama_runtime(hw: HardwareProfile) -> Tuple[str, str]:
    """
    Devuelve (ruta_binario, kind). Si no hay llama.cpp instalado, descarga
    el binario oficial precompilado en ~/.glynne/bin/.
    """
    cli, srv = _find_existing_llama_binaries()
    if srv:
        return srv, "llama-server"
    if cli:
        return cli, "llama-cli"

    os.makedirs(BIN_DIR, exist_ok=True)
    resp = requests.get(LLAMA_CPP_RELEASES_API, timeout=12)
    resp.raise_for_status()
    assets = resp.json().get("assets", [])
    asset = _pick_llama_asset(assets, hw)
    if not asset:
        if shutil.which("ollama"):
            return "ollama", "ollama"
        raise RuntimeError(
            "No se encontró un binario precompilado automático para esta arquitectura. "
            "Instala Ollama (https://ollama.com) o llama.cpp y vuelve a ejecutar."
        )

    dl_url = asset["browser_download_url"]
    archive_path = os.path.join(BIN_DIR, asset["name"])
    with requests.get(dl_url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(archive_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    if archive_path.endswith(".zip"):
        _safe_extract_zip(archive_path, BIN_DIR)
    elif archive_path.endswith(".tar.gz"):
        _safe_extract_tar(archive_path, BIN_DIR)
    os.remove(archive_path)

    cli, srv = _find_existing_llama_binaries()
    if srv:
        return srv, "llama-server"
    if cli:
        return cli, "llama-cli"
    raise RuntimeError("Se descargó llama.cpp pero no se encontró llama-server ni llama-cli.")


def ensure_model_downloaded(ev: ModelEvaluation) -> str:
    os.makedirs(MODELS_DIR, exist_ok=True)
    dest = os.path.join(MODELS_DIR, ev.filename)
    if os.path.isfile(dest) and verify_gguf_header(dest):
        return dest
    if os.path.isfile(dest):
        os.remove(dest)
    try:
        _download_file(ev, out_dir=MODELS_DIR)
        if not verify_gguf_header(dest):
            os.remove(dest)
            raise RuntimeError("El archivo descargado no es un GGUF válido.")
        return dest
    except Exception:
        # Fallback automático a Hugging Face CDN si el proxy intermedio hace timeout o devuelve HTML
        from dataclasses import replace

        hf_url = f"https://huggingface.co/{ev.model_id}/resolve/main/{ev.filename}?download=true"
        fallback_ev = replace(ev, download_url=hf_url)
        _download_file(fallback_ev, out_dir=MODELS_DIR)
        if not verify_gguf_header(dest):
            os.remove(dest)
            raise RuntimeError("El archivo descargado desde Hugging Face no es un GGUF válido.")
        return dest


def build_optimized_llama_args(profile: LocalProfile, port: Optional[int] = None) -> List[str]:
    """Construye los flags optimizados (-fa, -ctk q8_0, -ngl, -t) para el hardware."""
    args = [
        profile.runtime_bin,
        "-m", profile.model_path,
        "-ngl", str(profile.ngl),
        "-c", str(profile.context_tokens),
        "-t", str(profile.threads),
        "-fa",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
    ]
    if port is not None:
        args.extend(["--host", "127.0.0.1", "--port", str(port)])
    else:
        args.append("-cnv")
    return args


def _dir_size_bytes(path: str) -> int:
    total = 0
    if not os.path.exists(path):
        return 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return total


def purge_local_data() -> Dict[str, Any]:
    """
    Elimina ~/.glynne (modelos .gguf, binarios llama.cpp, Modelfile, profile.json)
    y borra el modelo 'glynne-local' de Ollama si existe.
    """
    freed_bytes = _dir_size_bytes(GLYNNE_HOME)
    removed_home = False
    removed_ollama = False

    if os.path.isdir(GLYNNE_HOME):
        shutil.rmtree(GLYNNE_HOME, ignore_errors=True)
        removed_home = True

    if shutil.which("ollama"):
        try:
            res = subprocess.run(
                ["ollama", "rm", "glynne-local"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
            removed_ollama = res.returncode == 0
        except Exception:
            pass

    return {
        "removed_home": removed_home,
        "home_path": GLYNNE_HOME,
        "removed_ollama_model": removed_ollama,
        "freed_gb": round(freed_bytes / (1024 ** 3), 2),
    }


def _ollama_template_for_model(filename: str) -> str:
    lower = filename.lower()
    if "gemma" in lower:
        return (
            'TEMPLATE """{{- range .Messages }}'
            '<start_of_turn>{{ if eq .Role "assistant" }}model{{ else }}user{{ end }}\n'
            '{{ if and (eq .Role "user") $.System }}{{ $.System }}\n\n{{ end }}{{ .Content }}<end_of_turn>\n'
            '{{- end }}<start_of_turn>model\n"""\n'
            'PARAMETER stop "<end_of_turn>"\n'
        )
    if "llama-3" in lower or "llama3" in lower:
        return (
            'TEMPLATE """{{- if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{- end }}'
            '{{- range .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>\n\n{{ .Content }}<|eot_id|>{{- end }}'
            '<|start_header_id|>assistant<|end_header_id|>\n\n"""\n'
            'PARAMETER stop "<|eot_id|>"\n'
        )
    if "phi-3" in lower or "phi3" in lower:
        return (
            'TEMPLATE """{{- if .System }}<|system|>\n{{ .System }}<|end|>\n{{- end }}'
            '{{- range .Messages }}<|{{ .Role }}|>\n{{ .Content }}<|end|>\n{{- end }}'
            '<|assistant|>\n"""\n'
            'PARAMETER stop "<|end|>"\n'
        )
    # ChatML estándar con soporte nativo de .Tools (Qwen 2.5, SmolLM2, DeepSeek-Qwen)
    return (
        'TEMPLATE """{{- if or .System .Tools }}<|im_start|>system\n'
        '{{- if .System }}{{ .System }}\n{{- end }}'
        '{{- if .Tools }}\n# Tools\nYou may call one or more functions to assist with the user query.\n'
        'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n'
        '{{- range .Tools }}{{ . }}\n{{- end }}</tools>\n'
        'For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n'
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
        '{{- end }}<|im_end|>\n{{- end }}'
        '{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}'
        '{{- if .ToolCalls }}\n{{- range .ToolCalls }}<tool_call>\n{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}\n</tool_call>{{- end }}{{- end }}'
        '<|im_end|>\n{{- end }}<|im_start|>assistant\n"""\n'
        'PARAMETER stop "<|im_end|>"\n'
        'PARAMETER stop "<tool_response>"\n'
    )


def ensure_ollama_model_ready(profile: LocalProfile) -> None:
    """Asegura que el servicio Ollama esté activo y el modelo `glynne-local` creado."""
    from .proxy import wait_for_server

    modelfile_path = os.path.join(GLYNNE_HOME, "Modelfile")
    tpl_block = _ollama_template_for_model(profile.filename)
    os.makedirs(GLYNNE_HOME, exist_ok=True)
    with open(modelfile_path, "w", encoding="utf-8") as mf:
        mf.write(
            f"FROM {profile.model_path}\n"
            f"{tpl_block}"
            f"PARAMETER num_ctx {profile.context_tokens}\n"
            f"PARAMETER num_gpu {profile.ngl}\n"
        )
    if not wait_for_server("http://127.0.0.1:11434", timeout=1.5):
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        wait_for_server("http://127.0.0.1:11434", timeout=10.0)
    subprocess.check_call(
        ["ollama", "create", "glynne-local", "-f", modelfile_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def launch_interactive_cli(profile: LocalProfile) -> int:
    """Ejecuta el chat interactivo directo en terminal con Memoria Grafo + Code Mode."""
    from .proxy import run_terminal_chat_over_server

    if profile.runtime_kind == "ollama":
        ensure_ollama_model_ready(profile)
        return run_terminal_chat_over_server(
            profile,
            upstream_override="http://127.0.0.1:11434",
            ollama_model_name="glynne-local",
        )

    srv_bin = shutil.which("llama-server") or _find_in_bin_dir("llama-server")
    if srv_bin:
        return run_terminal_chat_over_server(
            LocalProfile(**{**profile.to_dict(), "runtime_bin": srv_bin, "runtime_kind": "llama-server"})
        )

    cli_bin = shutil.which("llama-cli") or _find_in_bin_dir("llama-cli")
    if cli_bin:
        cmd = build_optimized_llama_args(
            LocalProfile(**{**profile.to_dict(), "runtime_bin": cli_bin, "runtime_kind": "llama-cli"}),
            port=None,
        )
        return subprocess.call(cmd)

    return run_terminal_chat_over_server(profile)
