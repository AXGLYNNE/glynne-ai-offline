"""
Sistema de memoria local por Grafo de Relaciones + Archivos Markdown (.md) + Code Mode Sandbox.
100% offline, sin dependencias externas, diseñado para latencia mínima en modelos pequeños.
"""

import ast
import contextlib
import io
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from .runtime import GLYNNE_HOME

MEMORY_DIR = os.path.join(GLYNNE_HOME, "memory")
NODES_DIR = os.path.join(MEMORY_DIR, "nodes")
GRAPH_PATH = os.path.join(MEMORY_DIR, "graph.json")
MAP_PATH = os.path.join(MEMORY_DIR, "MEMORY_MAP.md")

_FORBIDDEN_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
}
_ALLOWED_IMPORTS = {"json", "re", "math"}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return slug[:60] or "node"


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ]{2,}", text.lower()))


class MemoryGraphSDK:
    """SDK `mem` expuesto dentro del sandbox de Code Mode y usado por el Hot Path."""

    def __init__(self, base_dir: Optional[str] = None) -> None:
        self.base_dir = base_dir or MEMORY_DIR
        self.nodes_dir = os.path.join(self.base_dir, "nodes")
        self.graph_path = os.path.join(self.base_dir, "graph.json")
        self.map_path = os.path.join(self.base_dir, "MEMORY_MAP.md")
        os.makedirs(self.nodes_dir, exist_ok=True)
        self._graph = self._load_graph()

    def _load_graph(self) -> Dict[str, Any]:
        if os.path.isfile(self.graph_path):
            try:
                with open(self.graph_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "nodes" in data and "edges" in data:
                    return data
            except Exception:
                pass
        return {"nodes": {}, "edges": []}

    def _save_graph(self) -> None:
        os.makedirs(self.base_dir, exist_ok=True)
        with open(self.graph_path, "w", encoding="utf-8") as f:
            json.dump(self._graph, f, indent=2, ensure_ascii=False)
        self._write_mermaid_map()

    def _write_mermaid_map(self) -> None:
        lines = [
            "# GLYNNE Local Memory Map",
            "",
            "```mermaid",
            "graph LR",
        ]
        nodes = self._graph.get("nodes", {})
        for nid, info in nodes.items():
            safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", nid)
            cat = info.get("category", "general")
            lines.append(f'  {safe_id}["{nid} ({cat})"]')
        for edge in self._graph.get("edges", []):
            src = re.sub(r"[^a-zA-Z0-9_]", "_", edge["source"])
            dst = re.sub(r"[^a-zA-Z0-9_]", "_", edge["target"])
            rel = edge.get("relation", "related")
            lines.append(f"  {src} -->|{rel}| {dst}")
        lines.append("```")
        lines.append("")
        with open(self.map_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

    def read(self, node_id: str) -> str:
        nid = _slugify(node_id)
        md_path = os.path.join(self.nodes_dir, f"{nid}.md")
        if not os.path.isfile(md_path):
            return ""
        with open(md_path, "r", encoding="utf-8") as f:
            return f.read()

    def upsert(
        self,
        node_id: str,
        category: str,
        content: str,
        tags: Optional[List[str]] = None,
        links: Optional[List[Tuple[str, str]]] = None,
        score: float = 1.0,
    ) -> str:
        """Crea o actualiza un nodo .md atómico y registra sus relaciones."""
        nid = _slugify(node_id)
        now = int(time.time())
        md_path = os.path.join(self.nodes_dir, f"{nid}.md")
        tag_list = [str(t).strip().lower() for t in (tags or []) if str(t).strip()]

        md_body = (
            f"---\n"
            f"id: {nid}\n"
            f"category: {category}\n"
            f"tags: {', '.join(tag_list)}\n"
            f"updated_at: {now}\n"
            f"---\n\n"
            f"{content.strip()}\n"
        )
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_body)

        self._graph["nodes"][nid] = {
            "category": category,
            "tags": tag_list,
            "score": round(float(score), 3),
            "updated_at": now,
            "file": f"nodes/{nid}.md",
        }

        for rel, target in (links or []):
            self.link(nid, rel, target, save=False)

        self._save_graph()
        return nid

    def link(self, source: str, relation: str, target: str, save: bool = True) -> None:
        src = _slugify(source)
        dst = _slugify(target)
        rel = str(relation).strip().lower() or "related_to"

        # Evitar aristas duplicadas
        for e in self._graph["edges"]:
            if e["source"] == src and e["target"] == dst and e["relation"] == rel:
                return

        self._graph["edges"].append({
            "source": src,
            "relation": rel,
            "target": dst,
        })

        # Si reemplaza a un nodo existente, reducimos su score para futura poda
        if rel == "replaces" and dst in self._graph["nodes"]:
            self._graph["nodes"][dst]["score"] = min(
                self._graph["nodes"][dst].get("score", 1.0), 0.1
            )

        if save:
            self._save_graph()

    def query(self, text: str, hops: int = 1, limit: int = 3) -> List[Dict[str, str]]:
        """
        Hot Path (< 5 ms): busca nodos por coincidencia léxica y sigue `hops`
        en el grafo para devolver solo los .md más relevantes.
        """
        nodes = self._graph.get("nodes", {})
        if not nodes:
            return []

        q_tokens = _tokenize(text)
        scored: List[Tuple[float, str]] = []
        for nid, info in nodes.items():
            node_tokens = _tokenize(nid.replace("-", " ")) | _tokenize(info.get("category", ""))
            for t in info.get("tags", []):
                node_tokens |= _tokenize(t)
            md_text = self.read(nid)
            node_tokens |= _tokenize(md_text[:400])

            overlap = len(q_tokens & node_tokens)
            if overlap > 0:
                score = overlap * info.get("score", 1.0)
                scored.append((score, nid))

        scored.sort(reverse=True)
        selected_ids = [nid for _, nid in scored[:limit]]

        # Traversal de 1 salto en graph.json para traer contexto relacionado
        if hops > 0 and selected_ids:
            extra: List[str] = []
            for e in self._graph.get("edges", []):
                if e["source"] in selected_ids and e["target"] not in selected_ids and e["target"] in nodes:
                    extra.append(e["target"])
                elif e["target"] in selected_ids and e["source"] not in selected_ids and e["source"] in nodes:
                    extra.append(e["source"])
            for eid in extra:
                if len(selected_ids) >= limit + 1:
                    break
                if eid not in selected_ids:
                    selected_ids.append(eid)

        results: List[Dict[str, str]] = []
        for nid in selected_ids:
            content = self.read(nid)
            # Quitar frontmatter YAML para ahorrar tokens en el prompt
            body = content.split("---\n\n", 1)[-1].strip() if "---\n\n" in content else content
            results.append({
                "id": nid,
                "category": nodes[nid].get("category", "general"),
                "content": body[:600],
            })
        return results

    def prune(self, min_score: float = 0.25) -> Dict[str, Any]:
        """Elimina nodos obsoletos/reemplazados y limpia aristas huérfanas."""
        nodes = self._graph.get("nodes", {})
        removed: List[str] = []
        for nid in list(nodes.keys()):
            if nodes[nid].get("score", 1.0) < min_score:
                removed.append(nid)
                del nodes[nid]
                md_path = os.path.join(self.nodes_dir, f"{nid}.md")
                if os.path.isfile(md_path):
                    os.remove(md_path)

        valid_ids = set(nodes.keys())
        self._graph["edges"] = [
            e for e in self._graph.get("edges", [])
            if e["source"] in valid_ids and e["target"] in valid_ids
        ]
        self._save_graph()
        return {"removed": removed, "remaining_nodes": len(valid_ids)}

    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": len(self._graph.get("nodes", {})),
            "edges": len(self._graph.get("edges", [])),
            "memory_dir": self.base_dir,
            "map_path": self.map_path,
        }


def validate_code_mode_ast(code: str) -> None:
    """Valida el AST para evitar llamadas peligrosas, red o acceso fuera de `mem`."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORTS:
                    raise ValueError(f"Import no permitido en Code Mode: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in _ALLOWED_IMPORTS:
                raise ValueError(f"ImportFrom no permitido en Code Mode: {node.module}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise ValueError(f"Símbolo prohibido en Code Mode: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Acceso dunder prohibido: {node.attr}")


def execute_code_mode(code: str, sdk: Optional[MemoryGraphSDK] = None) -> Dict[str, Any]:
    """Ejecuta un script Python corto dentro del sandbox local contra `mem`."""
    mem = sdk or MemoryGraphSDK()
    try:
        validate_code_mode_ast(code)
    except Exception as e:
        return {"ok": False, "error": f"AST bloqueado: {e}"}

    safe_builtins = {
        "len": len, "min": min, "max": max, "sum": sum, "sorted": sorted,
        "enumerate": enumerate, "range": range, "str": str, "int": int,
        "float": float, "bool": bool, "list": list, "dict": dict, "set": set,
        "tuple": tuple, "print": print, "isinstance": isinstance,
    }
    from .device_tools import tool_list_dir, tool_mkdir, tool_open, tool_read_file, tool_write_file

    class _DeviceSDK:
        mkdir = staticmethod(tool_mkdir)
        list_dir = staticmethod(tool_list_dir)
        read_file = staticmethod(tool_read_file)
        write_file = staticmethod(tool_write_file)
        open = staticmethod(tool_open)

    env: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "mem": mem,
        "pc": _DeviceSDK(),
        "json": json,
        "re": re,
        "math": math,
    }
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<glynne-code-mode>", "exec"), env, env)
        return {
            "ok": True,
            "stdout": buf.getvalue().strip(),
            "stats": mem.stats(),
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "stdout": buf.getvalue().strip()}
