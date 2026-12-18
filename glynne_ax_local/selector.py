"""
Selector inteligente de modelos locales con presupuesto máximo de memoria (<= 30%).
Reutiliza glynne-ax-fit por debajo para auditar el hardware real y evitar congelar la PC.
"""

from typing import Any, Dict, List, Optional, Tuple

from glynne_ax_fit.catalog_data import EMBEDDED_CATALOG
from glynne_ax_fit.engine import ModelEvaluation, evaluate_catalog
from glynne_ax_fit.hardware import HardwareProfile, scan_hardware

# Modelos ligeros / destilados adicionales ideales para equipos promedio-bajos
EXTRA_LIGHT_MODELS: List[Dict[str, Any]] = [
    {
        "id": "bartowski/Qwen2.5-1.5B-Instruct-GGUF",
        "name": "Qwen 2.5 1.5B Instruct",
        "author": "Alibaba / bartowski",
        "category": "chat",
        "params_b": 1.54,
        "active_params_b": 1.54,
        "is_moe": False,
        "max_context": 32768,
        "base_quality": 65.0,
        "license": "Apache 2.0",
        "use_case": "Modelo ultra-ligero multilingüe ideal para 4 GB RAM.",
        "file_template": "Qwen2.5-1.5B-Instruct-{quant}.gguf",
        "known_quants": {"Q8_0": 1.64, "Q6_K": 1.27, "Q5_K_M": 1.12, "Q4_K_M": 0.99},
    },
    {
        "id": "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        "name": "DeepSeek R1 Distill 1.5B",
        "author": "DeepSeek / bartowski",
        "category": "reasoning",
        "params_b": 1.78,
        "active_params_b": 1.78,
        "is_moe": False,
        "max_context": 32768,
        "base_quality": 68.0,
        "license": "MIT",
        "use_case": "Razonamiento destilado en peso mínimo para CPU o GPUs pequeñas.",
        "file_template": "DeepSeek-R1-Distill-Qwen-1.5B-{quant}.gguf",
        "known_quants": {"Q8_0": 1.89, "Q6_K": 1.46, "Q5_K_M": 1.29, "Q4_K_M": 1.12},
    },
    {
        "id": "bartowski/Phi-3.5-mini-instruct-GGUF",
        "name": "Phi-3.5 Mini 3.8B",
        "author": "Microsoft / bartowski",
        "category": "coding",
        "params_b": 3.82,
        "active_params_b": 3.82,
        "is_moe": False,
        "max_context": 131072,
        "base_quality": 74.0,
        "license": "MIT",
        "use_case": "Razonamiento lógico y código de Microsoft para laptops de 8 GB.",
        "file_template": "Phi-3.5-mini-instruct-{quant}.gguf",
        "known_quants": {"Q8_0": 4.06, "Q6_K": 3.14, "Q5_K_M": 2.76, "Q4_K_M": 2.39},
    },
]


def _merged_catalog() -> List[Dict[str, Any]]:
    existing_ids = {m["id"] for m in EMBEDDED_CATALOG}
    merged = list(EMBEDDED_CATALOG)
    for item in EXTRA_LIGHT_MODELS:
        if item["id"] not in existing_ids:
            merged.append(item)
    return merged


def select_optimal_model(
    hw: Optional[HardwareProfile] = None,
    max_mem_pct: float = 30.0,
    use_case: str = "all",
    target_context: int = 8192,
) -> Tuple[HardwareProfile, ModelEvaluation, List[ModelEvaluation]]:
    """
    Escanea hardware (si no se provee) y elige el mejor modelo que consuma
    <= max_mem_pct de la memoria disponible (usando KV quant q8_0).
    Si ninguno baja de max_mem_pct, devuelve el más liviano ejecutable sin OOM.
    """
    profile = hw or scan_hardware()
    evals = evaluate_catalog(
        profile,
        catalog=_merged_catalog(),
        use_case_filter=use_case,
        target_context=target_context,
        kv_quant="q8_0",
    )
    runnable = [e for e in evals if e.run_mode != "OOM"]
    if not runnable:
        # Fallback extremo: menor peso en el catálogo completo
        return profile, min(evals, key=lambda e: e.file_size_gb), evals

    under_budget = [e for e in runnable if e.mem_usage_pct <= max_mem_pct]
    if under_budget:
        # En modo general ("all"), priorizamos modelos de chat/coding (3B+ si caben) sobre 1.5B de reasoning
        if use_case == "all":
            chat_or_code = [e for e in under_budget if e.category in ("chat", "coding") and e.params_b >= 2.5]
            pool = chat_or_code or under_budget
        else:
            pool = under_budget
        best = max(pool, key=lambda e: (e.run_mode == "VRAM", e.total_score))
        return profile, best, evals

    # En equipos muy modestos, elegir el de menor consumo porcentual
    lightest = min(runnable, key=lambda e: (e.mem_usage_pct, e.file_size_gb))
    return profile, lightest, evals
