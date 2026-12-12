"""Regla PSet1 y Dummy. La regla no usa el preprocesamiento de los candidatos."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

COLUMNAS_REGLA = ['EDAD', 'MINUTOS_180D', 'MINUTOS_180D_ANTERIORES']


def caida_participacion(X):
    reciente = X['MINUTOS_180D'].to_numpy(float)
    anterior = X['MINUTOS_180D_ANTERIORES'].to_numpy(float)
    conocida = np.isfinite(reciente) & np.isfinite(anterior) & (anterior > 0)
    return conocida & (3*reciente < 2*anterior), conocida


def regla(X):
    caida, _ = caida_participacion(X)
    return ((X['EDAD'].to_numpy(float) > 30) | caida).astype(np.int8)


class HeuristicaNegocio(ClassifierMixin, BaseEstimator):
    """Regla fija; aprende solo probabilidades empíricas por grupo para Brier/ranking."""
    def fit(self, X, y):
        a, y = regla(X), np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.probabilidades_ = np.array([y[a == i].mean() if (a == i).any() else y.mean() for i in (0, 1)])
        return self

    def predict(self, X):
        return regla(X)

    def predict_proba(self, X):
        p = self.probabilidades_[regla(X)]
        return np.column_stack([1-p, p])
