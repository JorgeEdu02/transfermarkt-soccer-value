"""Run only against the isolated local registry."""
import hashlib
import json
import os
import sys
import time
from urllib.request import Request, urlopen

from mlflow import MlflowClient

if os.environ.get("MLFLOW_TRACKING_URI") != "http://mlflow:5000" or sys.argv[1:] != ["--local"]:
    sys.exit("Solo para el registro local aislado")
client = MlflowClient(tracking_uri="http://mlflow:5000", registry_uri="http://mlflow:5000")
name = "transfermarkt-depreciacion-modelo"
alias = "champion"
datos = sys.stdin.buffer.read()
base = "http://localhost:8000"
tag = "pset4.individual_policy_v1"


def comprobar(v):
    ref = client.get_model_version(name, str(v))
    raw = ref.tags[tag]
    policy = json.loads(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    for _ in range(60):
        with urlopen(base + "/modelo", timeout=120) as response:
            meta = json.load(response)
        if meta["version"] == v:
            break
        time.sleep(1)
    req = Request(base + "/predecir", datos, {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        r = json.load(response)
    assert meta["version"] == r["version_modelo"] == v
    assert meta["policy_hash"] == r["policy_hash"] == digest
    for k in ["run_id", "probability_threshold", "economic_threshold_eur"]:
        assert meta[k] == r[k] == policy[k]
    assert not r["respaldo"] and r["run_id"] == ref.run_id
    assert r["clase_predicha"] == int(r["probabilidad"] >= r["probability_threshold"])
    assert r["revision_prioritaria"] == (r["score_economico"] >= r["economic_threshold_eur"])
    print(json.dumps(r), flush=True)


def actual():
    return int(client.get_model_version_by_alias(name, alias).version)


if actual() != 1 or int(client.get_model_version_by_alias(name, "challenger").version) != 2:
    sys.exit("Se requiere champion=1 y challenger=2")
comprobar(1)
try:
    client.set_registered_model_alias(name, alias, "2")
    comprobar(2)
finally:
    if actual() == 2:
        client.set_registered_model_alias(name, alias, "1")
    comprobar(1)
