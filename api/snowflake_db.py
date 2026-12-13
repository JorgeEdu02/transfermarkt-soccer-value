import os
import sqlite3
from contextlib import closing




INSERT = """INSERT INTO PREDICCIONES
(ID_PREDICCION, ID_LOTE, FECHA_UTC, ENTRADAS, SALIDA, NOMBRE_MODELO,
 VERSION_MODELO, RUN_ID, RESPALDO, LATENCIA_MS)
SELECT %s, %s, TO_TIMESTAMP_TZ(%s), PARSE_JSON(%s), PARSE_JSON(%s),
       %s, %s, %s, %s, %s"""


def guardar(filas, resultados):
    datos = [(r.id_prediccion, r.id_lote, r.timestamp_utc, j.model_dump_json(exclude_unset=True),
              r.model_dump_json(), r.nombre_modelo,
              r.version_modelo, r.run_id, r.respaldo, r.latencia_ms)
             for j, r in zip(filas, resultados, strict=True)]
    if os.getenv("AUDIT_BACKEND", "sqlite") == "sqlite":
        with closing(sqlite3.connect(os.getenv("SQLITE_PATH", "demo.db"))) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS PREDICCIONES
                (id_prediccion TEXT PRIMARY KEY, id_lote, fecha_utc, entradas, salida,
                 nombre_modelo, version_modelo, run_id, respaldo, latencia_ms)""")
            db.executemany("INSERT INTO PREDICCIONES VALUES (?,?,?,?,?,?,?,?,?,?)", datos)
        return
    import snowflake.connector
    config = {k.lower(): os.environ["SNOWFLAKE_" + k] for k in
              ("ACCOUNT", "USER", "PASSWORD", "WAREHOUSE", "DATABASE", "SCHEMA")}
    if os.getenv("SNOWFLAKE_ROLE"):
        config["role"] = os.environ["SNOWFLAKE_ROLE"]
    with snowflake.connector.connect(**config, autocommit=False, login_timeout=10) as db:
        with db.cursor() as cursor:
            for dato in datos:
                cursor.execute(INSERT, dato)
