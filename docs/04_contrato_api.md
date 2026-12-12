# Contrato de integración: servicio de predicción y Model Registry

## Registro

- Servidor interno: `http://mlflow:5000`; desde el host: `http://localhost:5001`.
- Modelo registrado: `transfermarkt-depreciacion-modelo`.
- Alias operativo: `champion`. Estado inicial restaurado: v1 Random Forest; `challenger`: v2 HGB.
- Política operativa: tag de versión `pset4.individual_policy_v1` (JSON). No utilizar el tag histórico `politica`, que describe Top-K.

## Inferencia

Una solicitud representa una observación de un jugador en una fecha de valoración. La entrada contiene las 49 características CORE, sin imputación ni codificación previa, según `src.seleccion.columnas_X(False)` y la firma del modelo registrado. Además requiere `PLAYER_ID`, `VALUATION_DATE` y `MARKET_VALUE_IN_EUR` (positivo, finito); `MINUTOS_180D` y `MINUTOS_180D_ANTERIORES` se conservan como insumos de la heurística, no como predictores CORE. No se requieren campos del target ni información futura. Validar tipos, campos obligatorios y nulos según el contrato y conservar los nulos permitidos.

Resolver `champion`, obtener la versión concreta, leer su política y cargar el modelo con `mlflow.sklearn.load_model('models:/transfermarkt-depreciacion-modelo/<version>')`. Verificar que el modelo y la política correspondan al mismo nombre, versión y run ID. El pipeline serializado ya contiene el preprocesamiento ajustado. Extraer la probabilidad de la clase positiva mediante `predict_proba`, localizando la clase `1` en `classes_`; no utilizar `predict` para la clasificación operativa.

- `probabilidad`: probabilidad estimada de depreciación de al menos 30 % a 12 meses (ventana ±90 días).
- `clase_predicha`: `int(probabilidad >= probability_threshold)`.
- `score_economico`: `probabilidad * MARKET_VALUE_IN_EUR`.
- `revision_prioritaria`: `score_economico >= economic_threshold_eur`.

La clase predicha y la recomendación de revisión son decisiones distintas. El score no es una estimación de la pérdida monetaria esperada. El umbral económico aproxima la capacidad histórica, pero no garantiza respetarla en todos los periodos; el holdout excedió dicha capacidad. No implementar Top-K ni un umbral fijo de 0,5.

## Cambio de versión

La API debe resolver el alias de nuevo en operación (por solicitud o mediante una política de refresco documentada). Si cambia, cargar y validar el conjunto modelo + política antes de sustituir el conjunto activo. No mezclar versiones durante una solicitud concurrente. Si la carga falla, no declarar que la nueva versión está sirviendo; aplicar el procedimiento de contingencia acordado en la sección 8 o devolver un error explícito.

En `/modelo`, exponer la versión realmente cargada, run ID, umbrales y, si se distingue, la versión a la que apunta el alias. Una prueba de integración deberá demostrar v1 → v2 → v1 sin reconstruir la imagen y comprobar que cambian conjuntamente los umbrales y la versión utilizada en `/predecir`.

## Trazabilidad

Propuesta de campos mínimos para la respuesta y/o auditoría en Snowflake (acordar nombres y tipos con el responsable de la API): identificador de predicción, timestamp UTC, jugador y fecha de valoración, versión concreta, run ID, hash SHA-256 del texto exacto del tag de política, probabilidad, clase, ambos umbrales, valor actual, score, recomendación, procedencia/snapshot de OBT cuando exista y referencia o hash de entrada. Registrar latencia, estado/error y modo de servicio. Si no hay probabilidad por uso de una contingencia heurística, no inventar una.

El Registry y su política versionada son la fuente de verdad de los umbrales. `config/politica_inicial.json` y los CSV son evidencia de su determinación, no una segunda configuración operativa.

## Alcance validado

Se verificó la carga y la inferencia individual de v1 y v2, la publicación de políticas, el rechazo histórico y el cambio de alias con rollback en el Registry aislado. Quedan pendientes la integración HTTP, la auditoría Snowflake y la prueba de promoción real con un candidato elegible.
