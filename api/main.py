import hashlib
import json
from datetime import datetime, timezone
import logging
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated
from uuid import uuid4

import numpy as np
from fastapi import Body, FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool

from .esquemas import Jugador, Resultado
from .modelo import ALIAS, NOMBRE, Registro, matriz, regla
from .snowflake_db import guardar

registro = Registro()


@asynccontextmanager
async def inicio(app):
    await run_in_threadpool(registro.obtener)
    yield


app = FastAPI(title="Riesgo de depreciacion", lifespan=inicio)


@app.get("/salud")
def salud():
    m, causa = registro.obtener()
    activo = m is not None
    return {"estado": "ok" if activo else "respaldo", "modelo_cargado": activo, "motivo": causa}


@app.get("/modelo")
def modelo():
    m, causa = registro.obtener()
    return {"nombre": NOMBRE if m else "regla_pset1", "alias": ALIAS if m else None,
            "version": m.version if m else None, "run_id": m.run_id if m else None,
            "respaldo": m is None, "motivo": causa,
            "probability_threshold": m.politica.probability_threshold if m else None,
            "economic_threshold_eur": m.politica.economic_threshold_eur if m else None,
            "policy_hash": m.politica.policy_hash if m else None}


def procesar(filas, lote):
    inicio = perf_counter()
    m, causa = registro.obtener()
    errores = []
    vistos = set()
    for i, j in enumerate(filas):
        loc = ["body", i] if lote else ["body"]
        clave = (j.PLAYER_ID, j.VALUATION_DATE)
        if clave in vistos:
            errores.append({"loc": loc + ["PLAYER_ID"], "msg": "Valoracion duplicada"})
        vistos.add(clave)
        if m:
            for campo, categorias in m.vocabulario.items():
                valor = getattr(j, campo)
                if valor is not None and valor not in categorias:
                    errores.append({"loc": loc + [campo], "msg": "Categoria desconocida"})
    if errores:
        raise HTTPException(422, errores)
    if m:
        try:
            p = m.pipeline.predict_proba(matriz(filas))[:, m.positiva]
            if len(p) != len(filas) or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
                raise ValueError("Probabilidades invalidas")
        except Exception as exc:
            logging.warning("Fallo de inferencia: %s", type(exc).__name__)
            m, causa = None, "inferencia_fallida"
    grupo = str(uuid4())
    fecha = datetime.now(timezone.utc).isoformat()
    pol = m.politica if m else None
    resultados = []
    for i, j in enumerate(filas):
        prob = float(p[i]) if m else None
        score = prob * j.MARKET_VALUE_IN_EUR if m else None
        clase = int(prob >= pol.probability_threshold) if m else None
        revisar = score >= pol.economic_threshold_eur if m else regla(j)
        entrada = json.dumps(j.model_dump(mode="json", exclude_unset=True),
                             sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        resultados.append(Resultado(
            id_prediccion=str(uuid4()), id_lote=grupo, timestamp_utc=fecha,
            PLAYER_ID=j.PLAYER_ID, VALUATION_DATE=j.VALUATION_DATE,
            MARKET_VALUE_IN_EUR=j.MARKET_VALUE_IN_EUR, obt_snapshot=j.obt_snapshot,
            entrada_sha256=hashlib.sha256(entrada.encode()).hexdigest(),
            nombre_modelo=NOMBRE if m else "regla_pset1",
            probabilidad=prob, score_economico=score, clase_predicha=clase,
            revision_prioritaria=revisar,
            decision="priorizar_revision" if revisar else "mantener_seguimiento",
            version_modelo=m.version if m else None, run_id=m.run_id if m else None,
            policy_hash=pol.policy_hash if m else None,
            probability_threshold=pol.probability_threshold if m else None,
            economic_threshold_eur=pol.economic_threshold_eur if m else None,
            respaldo=m is None, modo="modelo" if m else "heuristica",
            estado="ok" if m else "respaldo", error=causa, latencia_ms=0))
    duracion = round((perf_counter() - inicio)*1000, 3)
    for r in resultados:
        r.latencia_ms = duracion
    try:
        guardar(filas, resultados)
    except Exception as exc:
        logging.error("Registro fallido: %s", type(exc).__name__)
        raise HTTPException(503, "No se pudo confirmar el registro de predicciones") from None
    return resultados


@app.post("/predecir")
def predecir(jugador: Jugador) -> Resultado:
    return procesar([jugador], False)[0]


@app.post("/predecir/lote")
def plantilla(jugadores: Annotated[list[Jugador], Body(min_length=1, max_length=5000)]) -> list[Resultado]:
    return procesar(jugadores, True)
