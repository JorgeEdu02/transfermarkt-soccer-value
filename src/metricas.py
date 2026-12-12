"""Métricas aprobadas; no utilizan datos futuros para construir las alertas."""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, recall_score,
                             precision_score, fbeta_score, brier_score_loss)

METRICA_TECNICA = "roc_auc"
PRESUPUESTOS = (0.10, 0.20, 0.30)


def evaluar_scores(y, scores):
    return {"roc_auc": roc_auc_score(y, scores), "average_precision": average_precision_score(y, scores),
            "brier": brier_score_loss(y, scores)}


def evaluar_alertas(y, alertas, valor_actual, valor_futuro):
    y, a, v, f = map(np.asarray, (y, alertas, valor_actual, valor_futuro))
    if not (len(y) == len(a) == len(v) == len(f)) or not np.isin(y, [0, 1]).all() or not np.isin(a, [0, 1]).all() or not np.isfinite(v).all() or not np.isfinite(f).all():
        raise ValueError("Se requieren etiquetas, alertas y valores definitivos válidos")
    perdida = np.maximum(0, v-f)*(y == 1)
    omitida = perdida[a == 0].sum()
    total = perdida.sum()
    return {"recall": recall_score(y, a, zero_division=0), "precision": precision_score(y, a, zero_division=0),
            "f1": fbeta_score(y, a, beta=1, zero_division=0), "f2": fbeta_score(y, a, beta=2, zero_division=0),
            "tasa_alertas": a.mean(), "n_alertas": int(a.sum()),
            "perdida_valor_no_alertada_eur": float(omitida),
            "cobertura_monetaria": float(1-omitida/total) if total else np.nan}


def reduccion_no_alertada(omitida, referencia):
    return float(1-omitida/referencia) if referencia > 0 else np.nan


def alertas_top_k(scores, k, desempate):
    """Desempate fijo independiente de la etiqueta; exactamente k alertas."""
    s, d = np.asarray(scores), np.asarray(desempate)
    if not 0 <= k <= len(s) or len(s) != len(d) or not np.isfinite(s).all():
        raise ValueError("Presupuesto o scores inválidos")
    a = np.zeros(len(s), dtype=np.int8)
    a[np.lexsort((np.arange(len(s)), d, -s))[:k]] = 1
    return a
