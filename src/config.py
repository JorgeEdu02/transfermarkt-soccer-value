"""Rutas comunes. Los parámetros científicos se incorporan al aprobarlos."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
GOLD = RAIZ / "data" / "gold"
PROCESADOS = RAIZ / "data" / "processed"
CSVS = RAIZ / "outputs" / "csvs"
FIGS = RAIZ / "outputs" / "figs"

HORIZONTE_MESES = 12
TOLERANCIA_DIAS = 90
UMBRAL_DEPRECIACION = 30
OBJETIVO = 'TARGET_CAIDA30_12M'
