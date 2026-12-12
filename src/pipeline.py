"""Preparación común, ajustada exclusivamente por cada fit de entrenamiento."""
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from src.seleccion import columnas_X, columnas_pipeline

FEATURE_SETS = ("CORE", "CORE_G2")


def incluye_g2(feature_set):
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set inválido: {feature_set}")
    return feature_set == "CORE_G2"


def entradas(datos, feature_set="CORE"):
    return datos.loc[:, columnas_X(incluye_g2(feature_set))]


def a_float32(X):
    return np.asarray(X, dtype=np.float32)


def crear_preparacion(feature_set="CORE"):
    g = columnas_pipeline(incluye_g2(feature_set))
    return ColumnTransformer([
        ("completas", StandardScaler(), g["numericas_completas"]),
        ("mediana", Pipeline([
            ("imputar", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("escalar", StandardScaler()),
        ]), g["numericas_mediana"]),
        ("ausencia", MissingIndicator(features="all"), g["numericas_mediana"]),
        ("cero", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True)),
            ("escalar", StandardScaler()),
        ]), g["numericas_cero"]),
        ("categoricas", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="DESCONOCIDO", keep_empty_features=True)),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)),
        ]), g["categoricas"]),
        ("listas", "passthrough", g["ya_listas"]),
    ], remainder="drop", sparse_threshold=0)


def crear_pipeline(modelo=None, feature_set="CORE"):
    pasos = [("preparacion", crear_preparacion(feature_set)),
             ("float32", FunctionTransformer(a_float32, feature_names_out="one-to-one"))]
    if modelo is not None:
        pasos.append(("modelo", clone(modelo)))
    return Pipeline(pasos)
