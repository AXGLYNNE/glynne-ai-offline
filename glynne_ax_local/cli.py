"""
CLI principal para glynne-ax-local (glynne-local).
Un solo comando: la primera vez configura todo (hardware <= 30%, binario + .gguf);
las siguientes arranca el modelo guardado al instante y 100% offline.
"""

import argparse
import json
import os
import subprocess
import sys
from typing import List, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from glynne_ax_fit.cli import _render_hardware_panel, _render_models_table
from glynne_ax_fit.engine import ModelEvaluation

from . import __version__
from .runtime import (
    GLYNNE_HOME,
    PROFILE_PATH,
    LocalProfile,
    ensure_llama_runtime,
    ensure_model_downloaded,
    launch_interactive_cli,
    load_saved_profile,
    purge_local_data,
    save_profile,
)
from .selector import select_optimal_model

console = Console()


def _pick_model_interactively(
    recommended: ModelEvaluation,
    evals: List[ModelEvaluation],
    max_mem_pct: float,
    auto_select: bool = False,
) -> ModelEvaluation:
    """Muestra los modelos viables (<= max_mem_pct primero) y deja elegir al usuario."""
    runnable = [e for e in evals if e.run_mode != "OOM"]
    under_budget = [e for e in runnable if e.mem_usage_pct <= max_mem_pct]
    candidates = under_budget if under_budget else runnable[:8]

    # Asegurar que el recomendado esté primero en la lista
    ordered: List[ModelEvaluation] = [recommended]
    for item in candidates:
        if item.model_id != recommended.model_id or item.best_quant != recommended.best_quant:
            ordered.append(item)
    ordered = ordered[:10]

    pick_table = Table(
        title=f"Modelos recomendados para instalar (presupuesto <= {max_mem_pct:.0f}% memoria)",
        box=box.ROUNDED,
        header_style="bold green",
    )
    pick_table.add_column("#", justify="right", style="bold cyan", no_wrap=True)
    pick_table.add_column("Modelo", style="bold white")
    pick_table.add_column("Cuant.", style="magenta", no_wrap=True)
    pick_table.add_column("Peso", justify="right", no_wrap=True)
    pick_table.add_column("Mem%", justify="right", no_wrap=True)
    pick_table.add_column("Modo", justify="center", no_wrap=True)
    pick_table.add_column("tok/s", justify="right", no_wrap=True)

    for idx, ev in enumerate(ordered, start=1):
        tag = " [green](Recomendado)[/green]" if idx == 1 else ""
        pick_table.add_row(
            str(idx),
            f"{ev.name}{tag}",
            ev.best_quant,
            f"{ev.file_size_gb:.2f}G",
            f"{ev.mem_usage_pct:.1f}%",
            ev.run_mode,
            f"{ev.est_tok_s:.1f}",
        )
    console.print(pick_table)

    if auto_select or not sys.stdin.isatty():
        return recommended

    while True:
        try:
            raw = input(f"Elige el # del modelo a instalar [1-{len(ordered)}] (Enter = 1): ").strip()
        except (EOFError, KeyboardInterrupt):
            return recommended
        if not raw:
            return recommended
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(ordered):
                return ordered[idx - 1]
        console.print(f"[yellow]Ingresa un número entre 1 y {len(ordered)}.[/yellow]")


def _run_first_time_setup(
    max_mem_pct: float = 30.0,
    use_case: str = "all",
    context: int = 8192,
    auto_select: bool = False,
    lang: str = "es",
) -> LocalProfile:
    console.print(Panel(
        f"[bold white]GLYNNE AI-OFFLINE v{__version__} · CONFIGURACIÓN AUTOMÁTICA[/bold white]\n"
        f"[dim]Analizando hardware completo con glynne-ax-fit (presupuesto ideal <= {max_mem_pct:.0f}% memoria)...[/dim]",
        border_style="cyan",
    ))

    hw, recommended, evals = select_optimal_model(
        max_mem_pct=max_mem_pct,
        use_case=use_case,
        target_context=context,
    )

    _render_hardware_panel(hw)
    _render_models_table(evals, limit=25, lang=lang)

    best = _pick_model_interactively(
        recommended=recommended,
        evals=evals,
        max_mem_pct=max_mem_pct,
        auto_select=auto_select,
    )

    console.print(
        f"\n[green]✓ Modelo seleccionado:[/green] [bold]{best.name}[/bold] ({best.best_quant}) · "
        f"Peso: {best.file_size_gb:.2f} GB · Uso estimado: [bold]{best.mem_usage_pct:.1f}%[/bold] ({best.run_mode})"
    )

    runtime_bin, runtime_kind = ensure_llama_runtime(hw)
    console.print(f"[green]✓ Motor local listo:[/green] {runtime_kind} ({runtime_bin})")

    model_path = ensure_model_downloaded(best)
    console.print(f"[green]✓ Pesos descargados:[/green] {model_path}")

    ngl = 99 if best.run_mode == "VRAM" else (16 if "Híbrido" in best.run_mode else 0)
    profile = LocalProfile(
        model_id=best.model_id,
        model_name=best.name,
        filename=best.filename,
        model_path=model_path,
        quant=best.best_quant,
        mem_usage_pct=best.mem_usage_pct,
        run_mode=best.run_mode,
        context_tokens=best.context_tokens,
        ngl=ngl,
        threads=max(2, hw.cpu_cores_physical),
        runtime_bin=runtime_bin,
        runtime_kind=runtime_kind,
    )
    save_profile(profile)
    console.print(f"[dim]Perfil guardado en {PROFILE_PATH}. A partir de ahora funciona 100% sin internet.[/dim]\n")
    return profile


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glynne-ai-offline",
        description="IA local libre <=30%% RAM/VRAM con memoria grafo + Code Mode, 100%% offline.",
    )
    parser.add_argument("--setup", action="store_true", help="Re-evaluar hardware y elegir/reinstalar modelo")
    parser.add_argument("--max-mem", type=float, default=30.0, help="Presupuesto máximo de memoria en %% (por defecto 30)")
    parser.add_argument("--use-case", default="all", choices=["all", "coding", "reasoning", "chat"])
    parser.add_argument("--context", type=int, default=8192, help="Ventana de contexto objetivo")
    parser.add_argument("--lang", default="es", choices=["es", "en"], help="Idioma de la tabla de hardware (es/en)")
    parser.add_argument("--status", action="store_true", help="Mostrar perfil local guardado en JSON")
    parser.add_argument("--purge", action="store_true", help="Eliminar modelos, binarios y datos descargados (~/.glynne y Ollama)")
    parser.add_argument("--uninstall", action="store_true", help="Eliminar todos los datos descargados y desinstalar glynne-ai-offline")
    parser.add_argument("-y", "--yes", action="store_true", help="Confirmar sin preguntar al usar --purge o --uninstall")
    parser.add_argument("--mcp", action="store_true", help="Iniciar servidor MCP stdio offline (Code Mode)")
    parser.add_argument("--mem-map", action="store_true", help="Mostrar diagrama Mermaid y estadísticas del grafo de memoria")

    args = parser.parse_args(argv)

    if args.mcp:
        from .mcp_server import serve_mcp_stdio
        return serve_mcp_stdio()

    if args.mem_map:
        from .memory import MemoryGraphSDK
        sdk = MemoryGraphSDK()
        console.print(sdk.stats())
        if os.path.isfile(sdk.map_path):
            with open(sdk.map_path, "r", encoding="utf-8") as f:
                print(f.read())
        return 0

    if args.purge or args.uninstall:
        if not args.yes:
            action_desc = "eliminar todos los modelos/archivos descargados y desinstalar glynne-ax-local" if args.uninstall else "eliminar todos los modelos, binarios y datos descargados en ~/.glynne"
            try:
                ans = input(f"¿Seguro que deseas {action_desc}? [s/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans not in ("s", "si", "sí", "y", "yes"):
                console.print("[yellow]Operación cancelada.[/yellow]")
                return 0

        report = purge_local_data()
        if report["removed_home"]:
            console.print(f"[green]✓ Eliminado:[/green] {report['home_path']} ({report['freed_gb']:.2f} GB liberados)")
        else:
            console.print(f"[dim]No existía {report['home_path']}.[/dim]")
        if report["removed_ollama_model"]:
            console.print("[green]✓ Modelo 'glynne-local' eliminado de Ollama.[/green]")

        if args.uninstall:
            in_pipx = "pipx" in sys.prefix.lower()
            if in_pipx:
                console.print("[cyan]Instalado vía pipx. Ejecuta para completar la desinstalación del comando:[/cyan] pipx uninstall glynne-ai-offline")
            else:
                subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "glynne-ai-offline"])
                console.print("[bold green]✓ PC limpia: glynne-ai-offline y todos sus archivos han sido eliminados.[/bold green]")
        return 0

    profile = None if args.setup else load_saved_profile()

    if args.status:
        if not profile:
            print(json.dumps({"configured": False, "profile_path": PROFILE_PATH}, indent=2))
            return 0
        print(json.dumps({"configured": True, **profile.to_dict()}, indent=2, ensure_ascii=False))
        return 0

    if not profile:
        try:
            profile = _run_first_time_setup(
                max_mem_pct=args.max_mem,
                use_case=args.use_case,
                context=args.context,
                auto_select=args.yes,
                lang=args.lang,
            )
        except Exception as e:
            console.print(f"[red]Error durante la configuración inicial:[/red] {e}")
            return 1

    return launch_interactive_cli(profile)


if __name__ == "__main__":
    sys.exit(main())
