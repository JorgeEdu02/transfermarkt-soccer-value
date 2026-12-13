"""Replay prepared requests with a pinned MLflow model, without reading outcomes."""
import argparse
import hashlib
import importlib
import json
import shutil
import sys
import tempfile
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import regla
from src.pipeline import entradas
from src.seleccion import columnas_X, CATEGORICAS, NUMERICAS_COMPLETAS, YA_LISTAS

FEATURES = columnas_X(False)
INPUTS = FEATURES + ['PLAYER_ID', 'VALUATION_DATE', 'MARKET_VALUE_IN_EUR',
                     'MINUTOS_180D', 'MINUTOS_180D_ANTERIORES']
REGISTRY = importlib.import_module('04_gestion_versiones')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canonical(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def frame(rows):
    d = pd.DataFrame.from_records(rows, columns=INPUTS)
    for c in INPUTS:
        if c in CATEGORICAS:
            values = [row[c] for row in rows]
            require(all(x is None or isinstance(x, str) for x in values), f'Invalid category: {c}')
            d[c] = pd.Series([np.nan if x is None else x for x in values], dtype=object)
        elif c not in ['PLAYER_ID', 'VALUATION_DATE']:
            d[c] = pd.to_numeric(d[c], errors='raise').astype(float)
            require(not np.isinf(d[c]).any(), f'Nonfinite input: {c}')
    require(d.MARKET_VALUE_IN_EUR.gt(0).all(), 'Invalid market value')
    require(not d[NUMERICAS_COMPLETAS + YA_LISTAS].isna().any().any(), 'Missing required feature')
    require(d[YA_LISTAS].isin([0, 1]).all().all(), 'Invalid binary feature')
    return d


def scores(model, d):
    classes = np.asarray(model.classes_)
    require(len(classes) == 2 and set(classes.tolist()) == {0, 1}, 'Invalid class contract')
    p = np.asarray(model.predict_proba(entradas(d, 'CORE')))[:, np.flatnonzero(classes == 1)[0]]
    require(p.shape == (len(d),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probabilities')
    return p


def actions(p, v, info):
    s = p * v
    require(np.isfinite(s).all(), 'Nonfinite economic score')
    return p >= info['probability_threshold'], s, s >= info['economic_threshold_eur']


def check_individual(model, d, p, info):
    # Check representative rows and rows nearest both decision boundaries.
    v = d.MARKET_VALUE_IN_EUR.to_numpy(float)
    indices = {0, len(d)-1, int(np.argmin(abs(p-info['probability_threshold']))),
               int(np.argmin(abs(p*v-info['economic_threshold_eur'])))}
    for i in sorted(indices):
        one = scores(model, d.iloc[[i]])
        np.testing.assert_allclose(one, p[[i]], rtol=0, atol=1e-10)
        a, _, b = actions(one, v[[i]], info)
        require(bool(a[0]) == bool(p[i] >= info['probability_threshold']) and
                bool(b[0]) == bool(p[i]*v[i] >= info['economic_threshold_eur']), 'Individual decision differs')
    return len(indices)


def read_chunks(path, chunk_size, seen, period):
    rows, hashes, lines = [], [], []
    for line_no, line in enumerate(path.open(encoding='utf-8'), 1):
        row = json.loads(line)
        require(set(row) == set(INPUTS), f'Unexpected request fields at {path}:{line_no}')
        require(type(row['PLAYER_ID']) is int, 'Invalid player ID')
        t = date.fromisoformat(row['VALUATION_DATE'])
        require(date.fromisoformat(period['inicio']) <= t <= date.fromisoformat(period['cierre']), 'Request outside period')
        key = (row['PLAYER_ID'], row['VALUATION_DATE'])
        require(key not in seen, f'Duplicate request: {key}')
        seen.add(key)
        hashes.append(hashlib.sha256(canonical(row).encode()).hexdigest())
        rows.append(row)
        lines.append(line_no)
        if len(rows) == chunk_size:
            yield frame(rows), hashes, lines
            rows, hashes, lines = [], [], []
    if rows:
        yield frame(rows), hashes, lines


def replay(model, info, manifest, period, root, out, execution_id, chunk_size, seen):
    path = root / period['entradas']
    require(digest(path) == period['entradas_sha256'], f'Request file hash mismatch: {path}')
    target = out / f"{period['lote']}.csv"
    n = k = k_class = k_base = checked = 0
    sum_p = sum_score = elapsed = 0.0
    for d, hashes, lines in read_chunks(path, chunk_size, seen, period):
        t = time.perf_counter()
        p = scores(model, d)
        elapsed += time.perf_counter() - t
        v = d.MARKET_VALUE_IN_EUR.to_numpy(float)
        yhat, s, a = actions(p, v, info)
        # Independently check each chunk, not only the first one.
        if chunk_size > 1:
            checked += check_individual(model, d, p, info)
        h = regla(d)
        result = d[['PLAYER_ID', 'VALUATION_DATE', 'MARKET_VALUE_IN_EUR']].copy()
        result['prediction_id'] = [str(uuid.uuid5(uuid.UUID(execution_id), f'{player}:{day}'))
                                   for player, day in zip(d.PLAYER_ID, d.VALUATION_DATE)]
        result['execution_id'] = execution_id
        result['lote'] = period['lote']
        result['escenario'] = manifest['escenario']
        result['fecha_simulada'] = d.VALUATION_DATE
        result['timestamp_utc'] = utcnow()
        result['modo_servicio'] = 'local'
        result['estado'] = 'ok'
        result['model_name'] = REGISTRY.NAME
        result['model_version'] = info['version']
        result['run_id'] = info['run_id']
        result['policy_hash'] = info['policy_hash']
        result['probabilidad'] = p
        result['clase_predicha'] = yhat.astype(int)
        result['probability_threshold'] = info['probability_threshold']
        result['score_economico'] = s
        result['economic_threshold_eur'] = info['economic_threshold_eur']
        result['revision_prioritaria'] = a.astype(int)
        result['alerta_heuristica'] = h
        result['dataset_sha256'] = manifest['dataset_sha256']
        result['input_file'] = period['entradas']
        result['input_file_sha256'] = period['entradas_sha256']
        result['input_line'] = lines
        result['input_sha256'] = hashes
        result.to_csv(target, mode='a', header=n == 0, index=False)
        n += len(d)
        k += int(a.sum()); k_class += int(yhat.sum()); k_base += int(h.sum())
        sum_p += float(p.sum()); sum_score += float(s.sum())
    require(n > 0, f"Empty period: {period['lote']}")
    return dict(lote=period['lote'], inicio=period['inicio'], cierre=period['cierre'],
                model_version=info['version'], n=n, clasificaciones_positivas=k_class,
                revisiones=k, revisiones_heuristica=k_base, tasa_revision=k/n,
                tasa_heuristica=k_base/n, diferencia_tasa=(k-k_base)/n,
                probabilidad_media=sum_p/n, score_medio_eur=sum_score/n,
                segundos_predict_proba=elapsed, verificaciones_individuales=checked,
                predicciones=target.name, predicciones_sha256=digest(target))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/simulacion/historico/manifest.json'))
    parser.add_argument('--out', type=Path, default=Path('data/simulacion/predicciones_historico'))
    parser.add_argument('--uri', default='http://mlflow:5000')
    parser.add_argument('--expected-version', default='1')
    parser.add_argument('--lote', help='Replay only this period')
    parser.add_argument('--chunk-size', type=int, default=512)
    args = parser.parse_args()
    require(args.chunk_size > 0, 'Invalid chunk size')
    require(not args.out.exists(), f'Output already exists: {args.out}; use another --out')
    manifest = json.loads(args.manifest.read_text())
    require(manifest['schema_version'] == 1 and manifest['feature_set'] == 'CORE' and
            manifest['request_columns'] == INPUTS, 'Unexpected manifest contract')
    periods = [p for p in manifest['lotes'] if args.lote is None or p['lote'] == args.lote]
    require(bool(periods) and len({p['lote'] for p in periods}) == len(periods), 'Invalid periods')
    require(periods == sorted(periods, key=lambda p: p['inicio']), 'Periods not chronological')
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(args.uri)
    mlflow.set_registry_uri(args.uri)
    client = MlflowClient(tracking_uri=args.uri, registry_uri=args.uri)
    info = REGISTRY.by_alias(client, 'champion')
    require(info['version'] == str(args.expected_version) and info['feature_set'] == 'CORE', 'Unexpected champion')
    require(info['training_cutoff'] is not None and all(p['inicio'] >= info['training_cutoff'] for p in periods),
            'Replay precedes training cutoff')
    model = mlflow.sklearn.load_model(f"models:/{REGISTRY.NAME}/{info['version']}")
    execution_id = str(uuid.uuid4())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.replay-', dir=args.out.parent))
    seen, records = set(), []
    try:
        for period in periods:
            current = REGISTRY.by_alias(client, 'champion')
            require(REGISTRY.identity(info) == REGISTRY.identity(current), 'Champion changed during fixed-model replay')
            row = replay(model, info, manifest, period, args.manifest.parent, stage, execution_id, args.chunk_size, seen)
            records.append(row)
            print(f"{row['lote']}: {row['n']} requests, {row['revisiones']} reviews, {row['revisiones_heuristica']} baseline", flush=True)
        require(REGISTRY.identity(info) == REGISTRY.identity(REGISTRY.by_alias(client, 'champion')), 'Champion changed during replay')
        report = pd.DataFrame(records)
        require(len(seen) == int(report.n.sum()), 'Request count mismatch')
        report.to_csv(stage / 'resumen.csv', index=False)
        meta = dict(schema_version=1, execution_id=execution_id, scenario=manifest['escenario'],
                    mode='local', chunk_size=args.chunk_size, model=info,
                    dataset_sha256=manifest['dataset_sha256'], source_manifest_sha256=digest(args.manifest),
                    request_hash='sha256 canonical JSON sorted keys UTF-8', n=len(seen), periods=records,
                    note='Local computation only; no HTTP latency or outcomes evaluated')
        (stage / 'manifest.json').write_text(json.dumps(meta, indent=2, allow_nan=False) + '\n')
        stage.rename(args.out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print('Total:', len(seen), '| Output:', args.out)
    print('No outcomes read, training, HTTP calls or Registry changes.')


if __name__ == '__main__':
    main()
