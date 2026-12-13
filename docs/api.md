# Servicio de predicción

FastAPI usa el modelo y la política de MLflow según el [contrato](04_contrato_api.md). El registro restaurado y sus artefactos se mantienen fuera de Git.

## Arranque

Usa Docker Compose 2.24 o posterior desde la raíz. Si ya tienes una instancia local de la API en el puerto 8000 o de MLflow en el 5001, detén esos servicios antes de arrancar otra instancia. Cada proyecto Compose usa sus propios volúmenes.

1. Para un entorno nuevo, coloca el snapshot del PSet 3 y su archivo .sha256 en mlflow/. Ejecuta `bash scripts/import_mlflow.sh` con el volumen vacío y MLflow detenido. El script necesita realpath y sha256sum. Omite este paso si el registro ya está restaurado.
2. Copia la configuración con `test -f .env.api || cp .env.api.example .env.api`. El archivo local no se sube a Git.
3. Inicia el registro y la API.

```bash
docker compose up -d --build mlflow api
docker compose ps
curl -fsS http://localhost:8000/modelo
```

Para un registro inicial sin políticas, valida y publica los tags con el script del equipo. Ejecuta estos comandos solo en el registro inicial con champion 1 y challenger 2.

```bash
docker compose run --rm --no-deps -v "$PWD:/equipo:ro" -w /equipo api python scripts/04_publicar_politica.py --uri http://mlflow:5000
docker compose run --rm --no-deps -v "$PWD:/equipo:ro" -w /equipo api python scripts/04_publicar_politica.py --uri http://mlflow:5000 --apply
```

Comprueba que /modelo muestre respaldo=false, el run ID y los dos umbrales. El registro interno usa http://mlflow:5000 y su interfaz local usa http://localhost:5001. Swagger está en http://localhost:8000/docs.

## Consultas

```bash
curl -fsS http://localhost:8000/salud
curl -fsS http://localhost:8000/modelo
curl -fsS -H 'Content-Type: application/json' -d @examples/jugador.json http://localhost:8000/predecir
curl -fsS -H 'Content-Type: application/json' -d @examples/plantilla.json http://localhost:8000/predecir/lote
```

Dentro de Compose usa http://api:8000. Envía las 49 columnas CORE originales y los cinco campos adicionales del contrato. Los dos campos de minutos admiten null. Puedes incluir obt_snapshot para identificar el origen de la observación. El lote acepta entre 1 y 5000 valoraciones sin repetir jugador y fecha. Cada decisión es individual. La respuesta conserva el orden y utiliza la misma versión para todo el lote.

Con REFRESH_SECONDS=0 la API consulta champion en cada solicitud. Si el intervalo es positivo, la primera solicitud tras su vencimiento actualiza el modelo y la política. Cada solicitud conserva su versión hasta terminar. El hash policy_hash corresponde al texto UTF-8 del tag. El hash entrada_sha256 usa el JSON validado, claves ordenadas, separadores compactos y sin campos opcionales ausentes.

Si falta el modelo o la política, la API aplica la heurística de edad y minutos. El campo error indica el motivo. En ese modo, probabilidad, clase, score y umbrales quedan en null. Las categorías se comprueban contra el vocabulario cuando el modelo está disponible. Para forzar el respaldo establece FORCE_FALLBACK=true en .env.api y ejecuta `docker compose up -d --no-deps --force-recreate api`. Restablece false y repite el comando.

## Auditoría y pruebas

SQLite guarda cada resultado en /data/demo.db. Para usar Snowflake, ejecuta sql/predicciones.sql y configura AUDIT_BACKEND=snowflake y las variables SNOWFLAKE_* en .env.api. Recrea la API. SALIDA conserva el resultado completo. La latencia mide el tiempo hasta la decisión y excluye la escritura. Un error de auditoría devuelve 503. Las solicitudes inválidas devuelven 422.

```bash
python -m pip install -r tests/requirements-api.txt
python -m pytest -q
```

La prueba de integración crea un registro temporal. Para reproducir el ROC-AUC de las 63 083 observaciones históricas configura PSET3_DATA con el directorio de datos procesados y MLFLOW_TRACKING_URI=http://localhost:5001. La tolerancia absoluta de 0.000001 admite redondeo a seis decimales.

En un registro local aislado sin tráfico ni cambios concurrentes, ejecuta `bash rollback.sh --local`. Cambia temporalmente champion de 1 a 2 y vuelve a 1. Verifica versión, run ID, hash, umbrales y decisiones HTTP. Si el proceso se interrumpe, confirma el alias antes de reanudar el servicio.
