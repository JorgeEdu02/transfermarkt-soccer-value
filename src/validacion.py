"""Partición fija y CV expansiva por calendario, purgada por maduración."""
import hashlib
import json
import numpy as np
import pandas as pd
from src.config import OBJETIVO, PROCESADOS

INICIO = pd.Timestamp("2014-01-01")
CORTE = pd.Timestamp("2023-07-01")
SNAPSHOT = pd.Timestamp("2026-06-12")
ANIOS_CV = (2018, 2019, 2020, 2021)
SEMILLA = 42
CLAVES = ["PLAYER_ID", "VALUATION_DATE"]
ARCHIVO = PROCESADOS / "08_dataset_modelo.csv"
SPLIT = PROCESADOS / "09_split_manifest.csv"
CV = PROCESADOS / "09_cv_manifest.csv"
PROTOCOLO = PROCESADOS / "09_protocolo.json"


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def leer_datos(path=ARCHIVO, **kwargs):
    return pd.read_csv(path, parse_dates=["VALUATION_DATE", "FECHA_MADUREZ"], low_memory=False, **kwargs)


def construir_manifiestos(d):
    t, m = d.VALUATION_DATE, d.FECHA_MADUREZ
    if d[CLAVES].isna().any().any() or d.duplicated(CLAVES).any():
        raise ValueError("Claves ausentes o duplicadas")
    if not m.eq(t + pd.DateOffset(months=12) + pd.Timedelta(days=90)).all():
        raise ValueError("Maduración inconsistente con H12 ±90")
    madura = d.ESTADO_ETIQUETA.eq("etiquetada")
    if (madura & (m.gt(SNAPSHOT) | d[OBJETIVO].isna())).any():
        raise ValueError("Etiqueta madura inválida")
    rol = np.select([t.lt(INICIO), ~madura, t.lt(CORTE) & m.lt(CORTE), t.ge(CORTE)],
                    ["pre_2014", "no_definitiva", "train", "test"], default="purga")
    split = d[CLAVES].copy()
    split["split"] = rol
    train = d.loc[rol == "train"]
    cv = train[CLAVES].copy()
    for anio in ANIOS_CV:
        a, b = pd.Timestamp(f"{anio}-01-01"), pd.Timestamp(f"{anio+1}-01-01")
        cv[f"cv_{anio}"] = np.select([train.FECHA_MADUREZ.lt(a), train.VALUATION_DATE.ge(a) & train.VALUATION_DATE.lt(b), train.VALUATION_DATE.lt(a)], ["train", "val", "purga"], default="posterior")
    return split.reset_index(drop=True), cv.reset_index(drop=True)


def guardar_manifiestos(d, path=ARCHIVO):
    split, cv = construir_manifiestos(d)
    split.to_csv(SPLIT, index=False)
    cv.to_csv(CV, index=False)
    PROTOCOLO.write_text(json.dumps({"inicio": str(INICIO.date()), "corte": str(CORTE.date()), "snapshot": str(SNAPSHOT.date()), "anios_cv": ANIOS_CV, "semilla": SEMILLA, "sha256_dataset": sha256(path), "sha256_split": sha256(SPLIT), "sha256_cv": sha256(CV)}, indent=2)+"\n")
    return split, cv


def leer_manifiestos(d, path=ARCHIVO):
    p = json.loads(PROTOCOLO.read_text())
    for file, key in [(path, "sha256_dataset"), (SPLIT, "sha256_split"), (CV, "sha256_cv")]:
        if sha256(file) != p[key]:
            raise ValueError(f"Hash no coincide: {file}")
    s = pd.read_csv(SPLIT, parse_dates=["VALUATION_DATE"])
    c = pd.read_csv(CV, parse_dates=["VALUATION_DATE"])
    if not s[CLAVES].equals(d[CLAVES].reset_index(drop=True)) or not c[CLAVES].equals(d.loc[s.split.eq("train").to_numpy(), CLAVES].reset_index(drop=True)):
        raise ValueError("Manifiestos desalineados")
    return s, c


def indices_cv(cv):
    """Índices posicionales relativos al dataframe de entrenamiento reset_index."""
    return [(np.flatnonzero(cv[f"cv_{a}"].eq("train")), np.flatnonzero(cv[f"cv_{a}"].eq("val"))) for a in ANIOS_CV]


def cargar_experimento(path=ARCHIVO, incluir_test=False):
    """Acceso común. Holdout solo explícitamente en etapa final."""
    d = leer_datos(path)
    s, c = leer_manifiestos(d, path)
    train = d.loc[s.split.eq("train")].reset_index(drop=True)
    if incluir_test:
        return train, indices_cv(c), d.loc[s.split.eq("test")].reset_index(drop=True)
    return train, indices_cv(c)
