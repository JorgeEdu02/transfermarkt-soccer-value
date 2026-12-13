# transfermarkt-soccer-value
Servicio de predicción de depreciación de jugadores de fútbol: ELT, model versioning y despliegue de servicio con monitoreo


## Servicio de predicción

Consulta la [guía de FastAPI](docs/api.md) para iniciar el servicio, probar una predicción y verificar el rollback. El [contrato de integración](docs/04_contrato_api.md) define las entradas y la política de cada versión.

## Estructura prevista

```
proyecto_final/
├── docker-compose.yml
├── .env.example
├── requirements.txt
├── README.md
├── .github/
│ └── workflows/
│ ├── ci.yml
│ └── cd.yml
├── kestra/
│ ├── ingesta.yml
│ ├── produccion_lotes.yml
│ ├── monitoreo.yml
│ └── reentrenamiento.yml
├── dbt/
├── spark/
├── src/
│ ├── datos.py
│ ├── pipeline.py
│ └── reentrenar.py
├── notebooks/
│ ├── 01_eda.ipynb
│ ├── 02_features.ipynb
│ ├── 03_baseline_candidatos.ipynb
│ ├── 04_tuning.ipynb
│ ├── 05_seleccion.ipynb
│ ├── 06_simulacion_produccion.ipynb
│ └── 07_analisis_monitoreo.ipynb
├── api/
│ ├── Dockerfile
│ ├── main.py
│ └── esquemas.py
├── monitoreo/
│ ├── deriva.py
│ └── alertas.py
├── tests/
│ ├── fixtures/
│ ├── test_contrato.py
│ ├── test_modelo.py
│ └── test_comportamiento.py
└── docs/
├── arquitectura.png
├── modelo_dimensional.png
├── cambios.md
├── corridas.csv
├── predicciones.csv
├── monitoreo.csv
├── alertas.csv
├── reentrenamientos.csv
├── PSet4_memo_<apellido_1>_<apellido_2>.pdf
├── PSet4_presentacion_<apellido_1>_<apellido_2>.pdf
└── historial/
├── PSet1_memo_<apellido_1>_<apellido_2>.pdf
├── PSet1_pitch_<apellido_1>_<apellido_2>.pdf
├── PSet2_memo_<apellido_1>_<apellido_2>.pdf
└── PSet3_memo_<apellido_1>_<apellido_2>.pdf
```
