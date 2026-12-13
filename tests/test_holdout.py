import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from api.modelo import CORE, cargar


@pytest.mark.skipif(not os.getenv("PSET3_DATA"), reason="Requiere el snapshot del PSet 3")
def test_holdout():
    from mlflow import MlflowClient

    base = Path(os.environ["PSET3_DATA"])
    protocolo = json.loads((base/"09_protocolo.json").read_text())
    dataset = base/"08_dataset_modelo.csv"
    manifest = base/"09_split_manifest.csv"
    for path, key in [(dataset, "sha256_dataset"), (manifest, "sha256_split")]:
        with path.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == protocolo[key]
    claves = ["PLAYER_ID", "VALUATION_DATE"]
    target = "TARGET_CAIDA30_12M"
    split = pd.read_csv(manifest)
    datos = pd.read_csv(dataset, usecols=CORE + claves + [target], low_memory=False)
    assert datos[claves].equals(split[claves])
    test = datos.loc[split.split == "test"]
    assert len(test) == 63083
    m = cargar(None)
    esperado = MlflowClient().get_run(m.run_id).data.metrics["test_roc_auc"]
    p = m.pipeline.predict_proba(test[CORE])[:, m.positiva]
    assert roc_auc_score(test[target], p) == pytest.approx(esperado, abs=1e-6)
