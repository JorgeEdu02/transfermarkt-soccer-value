import hashlib
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main
from api.esquemas import Jugador
from api.modelo import NOMBRE, TAG, Registro, matriz, regla

FILAS = json.loads((Path(__file__).parents[1]/"examples/plantilla.json").read_text())


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path/"test.db"))
    monkeypatch.setenv("AUDIT_BACKEND", "sqlite")
    monkeypatch.setenv("FORCE_FALLBACK", "true")
    monkeypatch.setattr(main, "registro", Registro())
    with TestClient(main.app) as client:
        yield client


@pytest.mark.parametrize("cambio", [{"EDAD": "31"}, {"EDAD": -1}, {"TIENE_EVENTOS_365D": 2},
                                   {"otro": 1}, {"VALUATION_DATE": "2023-02-30"}, {}])
def test_entrada(cliente, cambio):
    fila = FILAS[0] | cambio
    if not cambio:
        del fila["EDAD"]
    r = cliente.post("/predecir", json=fila)
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"][-1] == next(iter(cambio), "EDAD")


def test_respaldo(cliente, tmp_path):
    assert not cliente.get("/salud").json()["modelo_cargado"]
    r = cliente.post("/predecir", json=FILAS[0])
    assert r.status_code == 200
    dato = r.json()
    assert dato["respaldo"] and dato["probabilidad"] is None
    assert dato["decision"] == "priorizar_revision"
    with sqlite3.connect(tmp_path/"test.db") as db:
        fila = db.execute("select entradas,salida from predicciones").fetchone()
    assert json.loads(fila[0]) == FILAS[0] and json.loads(fila[1]) == dato


@pytest.mark.parametrize("edad,actual,previo,alerta", [
    (30, 200, 300, False), (30.01, 200, 300, True), (25, 199, 300, True),
    (25, None, 300, False), (25, 0, 0, False)])
def test_regla(edad, actual, previo, alerta):
    j = Jugador(**(FILAS[0] | dict(EDAD=edad, MINUTOS_180D=actual,
                                   MINUTOS_180D_ANTERIORES=previo)))
    assert regla(j) == alerta


def test_sin_registro(cliente, monkeypatch):
    def fallo(_):
        raise ConnectionError()
    monkeypatch.setattr("api.modelo.cargar", fallo)
    monkeypatch.setenv("FORCE_FALLBACK", "false")
    assert cliente.post("/predecir", json=FILAS[1]).json()["respaldo"]


def test_error_auditoria(cliente, monkeypatch):
    monkeypatch.setattr(main, "guardar", lambda *_: 1/0)
    assert cliente.post("/predecir", json=FILAS[0]).status_code == 503


def test_duplicados(cliente):
    assert cliente.post("/predecir/lote", json=FILAS*2).status_code == 422


def test_mlflow(cliente, tmp_path, monkeypatch):
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    monkeypatch.setenv("FORCE_FALLBACK", "false")
    monkeypatch.chdir(tmp_path)
    main.registro.intervalo = 0
    client = mlflow.MlflowClient()
    client.create_registered_model(NOMBRE)
    x = matriz([Jugador(**j) for j in FILAS])
    prep = ColumnTransformer([("categoricas", Pipeline([("codificar", OneHotEncoder())]),
                               ["COUNTRY_OF_BIRTH", "COMPETITION_ID"])])
    pipe = Pipeline([("preparacion", prep), ("modelo", DummyClassifier())]).fit(x, [0, 1])
    path = tmp_path/"modelo"
    mlflow.sklearn.save_model(pipe, str(path), signature=infer_signature(x, pipe.predict(x)),
                              pip_requirements=["scikit-learn"])
    tags = {}
    for v, umbral, eur in [(1, 0.4, 2000000), (2, 0.6, 1250000)]:
        run = client.create_run("0")
        client.create_model_version(NOMBRE, path.as_uri(), run.info.run_id)
        tags[v] = json.dumps(dict(schema_version=1, model_name=NOMBRE, model_version=str(v),
                                  run_id=run.info.run_id, comparison=">=",
                                  economic_score="p * MARKET_VALUE_IN_EUR",
                                  probability_threshold=umbral, economic_threshold_eur=eur))
        client.set_model_version_tag(NOMBRE, str(v), TAG, tags[v])
    for version in [1, 2, 1]:
        client.set_registered_model_alias(NOMBRE, "champion", str(version))
        meta = cliente.get("/modelo").json()
        assert meta["version"] == version
        r = cliente.post("/predecir", json=FILAS[0])
        assert r.status_code == 200 and r.json()["probabilidad"] == 0.5
        out = r.json()
        assert out["version_modelo"] == version
        assert out["policy_hash"] == hashlib.sha256(tags[version].encode()).hexdigest()
        for key in ["run_id", "economic_threshold_eur", "probability_threshold"]:
            assert meta[key] == out[key] == json.loads(tags[version])[key]
        assert out["clase_predicha"] == int(version == 1)
        assert out["revision_prioritaria"] == (version == 2)
        assert out["score_economico"] == 1250000
        assert "k" not in out
    r = cliente.post("/predecir", json=FILAS[0] | {"COMPETITION_ID": "XXX"})
    assert r.status_code == 422 and r.json()["detail"][0]["loc"][-1] == "COMPETITION_ID"
    a, b = cliente.post("/predecir/lote", json=FILAS).json()
    assert a["decision"] == "mantener_seguimiento"
    assert b["decision"] == "priorizar_revision" and b["version_modelo"] == 1
    assert a["clase_predicha"] == out["clase_predicha"]
    assert a["id_lote"] == b["id_lote"] and a["id_prediccion"] != b["id_prediccion"]

    client.delete_model_version_tag(NOMBRE, "1", TAG)
    assert cliente.get("/modelo").json()["motivo"] == "politica_ausente"
    for cambio in [{"run_id":"otro"}, {"model_version":"2"}, {"model_name":"otro"},
                   {"economic_threshold_eur":-1}, {"probability_threshold":1.5},
                   {"comparison":">"}, {"probability_threshold":True}]:
        bad = json.dumps(json.loads(tags[1]) | cambio)
        client.set_model_version_tag(NOMBRE, "1", TAG, bad)
        result = cliente.post("/predecir", json=FILAS[0]).json()
        assert result["respaldo"] and result["version_modelo"] is None
        assert result["clase_predicha"] is result["policy_hash"] is None
    nuevo = json.dumps(json.loads(tags[1]) | {"probability_threshold":0.5}, indent=2)
    client.set_model_version_tag(NOMBRE, "1", TAG, nuevo)
    dato = cliente.post("/predecir", json=FILAS[0]).json()
    assert dato["clase_predicha"] == 1 and dato["policy_hash"] == hashlib.sha256(nuevo.encode()).hexdigest()


def test_snowflake(cliente, monkeypatch):
    from unittest.mock import MagicMock
    import snowflake.connector

    for key in ("ACCOUNT", "USER", "PASSWORD", "WAREHOUSE", "DATABASE", "SCHEMA"):
        monkeypatch.setenv("SNOWFLAKE_" + key, "test")
    monkeypatch.setenv("AUDIT_BACKEND", "snowflake")
    conectar = MagicMock()
    monkeypatch.setattr(snowflake.connector, "connect", conectar)
    r = cliente.post("/predecir/lote", json=FILAS)
    assert r.status_code == 200
    db = conectar.return_value.__enter__.return_value
    cursor = db.cursor.return_value.__enter__.return_value
    assert cursor.execute.call_count == 2
    sql, params = cursor.execute.call_args.args
    assert "PARSE_JSON" in sql and params[0] == r.json()[1]["id_prediccion"]
    assert json.loads(params[3]) == FILAS[1]
    assert json.loads(params[4]) == r.json()[1]


def test_politicas_del_equipo():
    import runpy
    from types import SimpleNamespace
    root = Path(__file__).resolve().parents[1]
    script = runpy.run_path(str(root/"scripts/04_publicar_politica.py"))

    class RegistroInicial:
        def get_model_version(self, name, version):
            _, modelo, run = script["EXPECTED"][version]
            return SimpleNamespace(status="READY", run_id=run, tags={"finalista_id": modelo})

        def get_model_version_by_alias(self, name, alias):
            return SimpleNamespace(version="1" if alias == "champion" else "2")

    prepared = script["prepare"](RegistroInicial(), root/"config/politica_inicial.json",
                                 root/"outputs/csvs/04_politica_individual_holdout.csv")
    hashes = [hashlib.sha256(raw.encode()).hexdigest() for _, raw, _ in prepared]
    assert hashes == ["ffa4954472d52c81710daf2cd7cfa2ab94f897262cc51c188b848251d4f0a2dd",
                      "94d9b5ef79eb7ad0ea643c845ca2447cc3081f16f4d27b2ba3fba3bdfe90f251"]


def test_concurrencia(cliente, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import numpy as np
    from api.modelo import Modelo, Politica

    iniciado, seguir = Event(), Event()

    class Pipeline:
        def __init__(self, version):
            self.version = version

        def predict_proba(self, x):
            assert x.shape[1] == 49 and x["LOG_RET_6M"].isna().all()
            if self.version == 1:
                iniciado.set()
                assert seguir.wait(10)
            return np.array([[0.3, 0.7]])

    modelos = iter([Modelo(Pipeline(v), v, str(v), {}, Politica(v/5, v*1e6, str(v)), 0)
                    for v in [1, 2]])
    monkeypatch.setattr(main.registro, "obtener", lambda: (next(modelos), None))
    with ThreadPoolExecutor(2) as pool:
        primero = pool.submit(cliente.post, "/predecir", json=FILAS[0])
        assert iniciado.wait(5)
        try:
            b = cliente.post("/predecir", json=FILAS[1]).json()
        finally:
            seguir.set()
        a = primero.result().json()
    assert [a["version_modelo"], b["version_modelo"]] == [1, 2]
    assert [a["policy_hash"], b["policy_hash"]] == ["1", "2"]
    assert [a["clase_predicha"], b["clase_predicha"]] == [1, 0]
    assert a["probabilidad"] == b["probabilidad"] == 0.3
