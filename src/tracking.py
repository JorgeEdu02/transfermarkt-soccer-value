"""Registro real en MLflow; sin sustitutos ni IDs fabricados."""
import os
import subprocess
import json
import math
from src.config import RAIZ, PROCESADOS

EXPERIMENTO = 'transfermarkt-depreciacion'


def commit_git():
    try:
        return subprocess.check_output(['git','rev-parse','HEAD'], cwd=RAIZ, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'no_disponible'


def registrar_baseline(nombre, modelo, X, resumen, parametros, artefactos):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000'))
    mlflow.set_experiment(EXPERIMENTO)
    protocolo = json.loads((PROCESADOS/'09_protocolo.json').read_text())
    with mlflow.start_run(run_name=nombre) as run:
        mlflow.set_tags({'fase':'baseline','familia':nombre,'git_commit':commit_git(), 'feature_set':parametros['feature_set']})
        mlflow.log_params({**parametros, 'tabla_origen':'fact_player_valuation + Gold (OBT ML)', **protocolo})
        mlflow.log_metrics({k:float(v) for k,v in resumen.items() if math.isfinite(float(v))})
        for path in artefactos:
            mlflow.log_artifact(str(path))
        ejemplo = X.head(5).copy()
        mlflow.sklearn.log_model(modelo, name='modelo', signature=infer_signature(ejemplo, modelo.predict(ejemplo)), input_example=ejemplo, code_paths=[str(RAIZ/'src')])
        run_id = run.info.run_id
    mlflow.search_runs(experiment_ids=[mlflow.get_experiment_by_name(EXPERIMENTO).experiment_id]).to_csv(RAIZ/'docs'/'corridas.csv', index=False)
    return run_id
