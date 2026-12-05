"""Utilidades compartidas por los notebooks: rutas, semilla, estilo de gráficos y guardado de resultados."""
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "docs" / "figures"
RESULTS = ROOT / "docs" / "results"

SEED = 42

# Paleta fija para todo el proyecto (cumplidor / incumplidor y acciones del agente)
C_GOOD = "#2b6cb0"   # azul: cliente cumplidor
C_BAD = "#c53030"    # rojo: incumplimiento
C_NEUTRAL = "#718096"
ACTION_COLORS = {"Aprobar": "#2f855a", "Rechazar": "#c53030", "Revisar": "#d69e2e"}
CLUSTER_PALETTE = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#c53030", "#319795", "#b7791f", "#d53f8c"]


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def setup_plots():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name: str):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")


def _clean(obj):
    """Convierte NaN/inf en None y tipos numpy en nativos para que el JSON sea estándar."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    return obj


def save_results(name: str, data: dict):
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(_clean(data), f, indent=2, ensure_ascii=False, default=float, allow_nan=False)


def load_results(name: str) -> dict:
    with open(RESULTS / f"{name}.json", encoding="utf-8") as f:
        return json.load(f)
