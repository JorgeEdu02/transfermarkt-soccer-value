"""Compare registered models and manage the production alias explicitly."""
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

NAME = 'transfermarkt-depreciacion-modelo'
TAG = 'pset4.individual_policy_v1'
PREVIOUS = 'previous_champion'
INITIAL_CUTOFF = {
    'f988a574d9204765bbd1e7432ac5810f': '2023-07-01',
    '0f21c335969841cf806fe58bd502b658': '2023-07-01',
}
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def model_info(client, version):
    version = str(version)
    mv = client.get_model_version(NAME, version)
    require(mv.status == 'READY', f'Version {version} is not ready')
    raw = mv.tags.get(TAG)
    require(raw is not None, f'Version {version} has no individual policy')
    p = json.loads(raw)
    require(p['model_name'] == NAME and str(p['model_version']) == version
            and p['run_id'] == mv.run_id and p['schema_version'] == 1
            and p['comparison'] == '>=' and p['economic_score'] == 'p * MARKET_VALUE_IN_EUR',
            'Policy identity mismatch')
    t, s, sd = (float(p[k]) for k in ('probability_threshold', 'economic_threshold_eur', 'cv_reduction_sd'))
    require(all(map(math.isfinite, (t, s, sd))) and 0 <= t <= 1 and s >= 0 and sd >= 0,
            'Invalid policy thresholds')
    cutoff = INITIAL_CUTOFF.get(mv.run_id, mv.tags.get('pset4.training_cutoff'))
    return dict(version=version, run_id=mv.run_id, policy_hash=hashlib.sha256(raw.encode()).hexdigest(),
                probability_threshold=t, economic_threshold_eur=s, cv_reduction_sd=sd,
                training_cutoff=cutoff, feature_set=mv.tags.get('feature_set'), policy=p)


def by_alias(client, alias):
    return model_info(client, client.get_model_version_by_alias(NAME, alias).version)


def identity(info):
    return {k: info[k] for k in ('version', 'run_id', 'policy_hash', 'training_cutoff')}


def pair(client):
    c, h = (by_alias(client, alias) for alias in ('champion', 'challenger'))
    require(c['version'] != h['version'], 'Register a distinct challenger before comparison')
    return c, h


def decision(c, h, metrics):
    n = metrics['n']
    k = metrics['heuristic_alerts']
    loss = metrics['heuristic_loss']
    a, b = metrics['champion'], metrics['challenger']
    require(type(n) is int and n > 0 and type(k) is int and 0 <= k <= n, 'Invalid cohort counts')
    require(math.isfinite(loss) and loss >= 0, 'Invalid baseline loss')
    for m in (a, b):
        require(type(m['alerts']) is int and 0 <= m['alerts'] <= n, 'Invalid alert count')
        require(math.isfinite(m['loss']) and m['loss'] >= 0, 'Invalid loss')
    ra = 1-a['loss']/loss if loss > 0 else None
    rb = 1-b['loss']/loss if loss > 0 else None
    delta = rb-ra if loss > 0 else None
    margin = c['cv_reduction_sd']
    checks = dict(defined_business_metric=loss > 0,
                  improvement_exceeds_cv_sd=delta is not None and delta > margin,
                  within_heuristic_capacity=b['alerts'] <= k,
                  no_extra_reviews_vs_champion=b['alerts'] <= a['alerts'])
    return dict(champion_reduction=ra, challenger_reduction=rb, improvement=delta,
                required_margin=margin, checks=checks, eligible=all(checks.values()))


def historical(client, path):
    c, h = pair(client)
    sha = digest(path)
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    metrics = {}
    for role, info in [('champion', c), ('challenger', h)]:
        require(info['policy'].get('holdout_evidence_sha256') == sha, 'Historical evidence hash mismatch')
        selected = [r for r in rows if r['version'] == info['version'] and r['politica'] == 'priorizacion']
        require(len(selected) == 1, 'Missing or duplicate historical evidence')
        r = selected[0]
        base = dict(n=int(r['n']), heuristic_alerts=int(r['n_alertas_heuristica']),
                    heuristic_loss=float(r['perdida_heuristica']))
        if not metrics:
            metrics.update(base)
        else:
            require(all(metrics[k] == v for k, v in base.items()), 'Historical baseline mismatch')
        metrics[role] = dict(alerts=int(r['n_alertas']), loss=float(r['perdida_valor_no_alertada_eur']),
                             roc_auc=float(r['roc_auc']))
    return report(c, h, metrics, 'historical', dict(sha256=sha, source=str(path)))


def report(c, h, metrics, kind, cohort):
    return dict(schema_version=1, model_name=NAME, kind=kind, cohort=cohort,
                champion=identity(c), challenger=identity(h), metrics=metrics,
                decision=decision(c, h, metrics))


def compare(client, uri, path, start, end, as_of):
    import mlflow
    import mlflow.sklearn
    import numpy as np
    import pandas as pd
    from src.baselines import regla
    from src.config import OBJETIVO
    from src.metricas import evaluar_alertas, evaluar_scores
    from src.pipeline import entradas

    c, h = pair(client)
    a, b, now = map(pd.Timestamp, (start, end, as_of))
    require(a < b <= now, 'Invalid evaluation window')
    for info in (c, h):
        require(info['training_cutoff'] is not None and a >= pd.Timestamp(info['training_cutoff']),
                'Evaluation must start at or after both training cutoffs')
        require(info['feature_set'] == 'CORE', 'Unexpected feature contract')
    sha = digest(path)
    d = pd.read_csv(path, parse_dates=['VALUATION_DATE', 'FECHA_MADUREZ'], low_memory=False)
    require(digest(path) == sha, 'Dataset changed during read')
    keys = ['PLAYER_ID', 'VALUATION_DATE']
    require(not d[keys].isna().any().any() and not d.duplicated(keys).any(), 'Invalid dataset keys')
    window = d.loc[d.VALUATION_DATE.ge(a) & d.VALUATION_DATE.lt(b)].copy()
    require(not window.empty, 'Empty evaluation window')
    require(window.FECHA_MADUREZ.eq(window.VALUATION_DATE + pd.DateOffset(months=12)
                                   + pd.Timedelta(days=90)).all(), 'Invalid maturity dates')
    require(window.FECHA_MADUREZ.le(now).all(), 'Evaluation window is not fully mature')
    d = window.loc[window.ESTADO_ETIQUETA.eq('etiquetada')].sort_values(keys)
    require(not d.empty, 'No definitive labels')
    y = d[OBJETIVO].to_numpy()
    v, f = (d[k].to_numpy(float) for k in ('MARKET_VALUE_IN_EUR', 'FUT_VALOR_EUR'))
    require(np.isin(y, [0, 1]).all() and np.isfinite(v).all() and np.isfinite(f).all()
            and (v > 0).all() and (f >= 0).all(), 'Invalid target or valuation')
    require(np.array_equal(y, (100*f <= 70*v).astype(int)), 'Target inconsistency')
    ref = evaluar_alertas(y, regla(d), v, f)
    metrics = dict(n=len(d), heuristic_alerts=ref['n_alertas'], heuristic_loss=ref['perdida_valor_no_alertada_eur'])
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    for role, info in [('champion', c), ('challenger', h)]:
        model = mlflow.sklearn.load_model(f'models:/{NAME}/{info["version"]}')
        p = model.predict_proba(entradas(d, 'CORE'))[:, list(model.classes_).index(1)]
        require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probabilities')
        m = evaluar_alertas(y, (p*v >= info['economic_threshold_eur']).astype(int), v, f)
        metrics[role] = dict(alerts=m['n_alertas'], loss=m['perdida_valor_no_alertada_eur'],
                             roc_auc=evaluar_scores(y, p)['roc_auc'] if len(np.unique(y)) == 2 else None)
    require(all(identity(x) == identity(z) for x, z in zip((c, h), pair(client))), 'Aliases or policies changed')
    return report(c, h, metrics, 'evaluation', dict(sha256=sha, source=str(path), start=start,
                  end_exclusive=end, as_of=as_of, excluded_unknown=len(window)-len(d)))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def print_json(value):
    print(json.dumps(value, indent=2, allow_nan=False))


def audit(path, event):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(dict(timestamp=datetime.now(timezone.utc).isoformat(), **event), allow_nan=False)+'\n')
        f.flush()
        import os
        os.fsync(f.fileno())


def move(client, args, old, new, operation, evidence=None):
    require(old['version'] != new['version'], 'Champion already points to requested version')
    event = dict(operation=operation, previous=identity(old), target=identity(new),
                 actor=args.actor, reason=args.reason, evidence_sha256=evidence)
    print_json(event)
    if not args.apply:
        print('Dry run. No alias changes.')
        return
    import fcntl
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    with args.audit.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(identity(by_alias(client, 'champion')) == identity(old), 'Champion changed; abort')
        require(identity(model_info(client, new['version'])) == identity(new), 'Target policy changed; abort')
        if operation == 'rollback':
            require(identity(by_alias(client, PREVIOUS)) == identity(new), 'Rollback pointer changed; abort')
        else:
            require(identity(by_alias(client, 'challenger')) == identity(new), 'Challenger changed; abort')
        audit(args.audit, dict(event, state='requested'))
        if operation != 'rollback':
            client.set_registered_model_alias(NAME, PREVIOUS, old['version'])
            require(identity(by_alias(client, PREVIOUS)) == identity(old), 'Rollback pointer verification failed')
        client.set_registered_model_alias(NAME, 'champion', new['version'])
        require(identity(by_alias(client, 'champion')) == identity(new), 'Champion verification failed')
        audit(args.audit, dict(event, state='applied'))
    print(f'Champion: {old["version"]} -> {new["version"]}')


def main():
    from mlflow import MlflowClient
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uri', default='http://localhost:5000')
    parser.add_argument('--audit', type=Path, default=Path('outputs/versionado/eventos.jsonl'))
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    p = sub.add_parser('historical')
    p.add_argument('--evidence', type=Path, default=Path('outputs/csvs/04_politica_individual_holdout.csv'))
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('compare')
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--as-of', required=True)
    p.add_argument('--out', type=Path, required=True)
    for command in ('promote', 'reject', 'demo-activate', 'rollback'):
        p = sub.add_parser(command)
        p.add_argument('--actor', required=True)
        p.add_argument('--reason', required=True)
        p.add_argument('--apply', action='store_true')
        if command in ('promote', 'reject'):
            p.add_argument('--evidence', type=Path, required=True)
        else:
            p.add_argument('--expected-current', required=True)
            p.add_argument('--to', required=True)
    args = parser.parse_args()
    client = MlflowClient(tracking_uri=args.uri, registry_uri=args.uri)
    if args.command == 'status':
        aliases = client.get_registered_model(NAME).aliases
        print_json({a: model_info(client, v) for a, v in aliases.items()})
    elif args.command in ('historical', 'compare'):
        result = historical(client, args.evidence) if args.command == 'historical' else compare(
            client, args.uri, args.dataset, args.start, args.end, args.as_of)
        save_json(args.out, result)
        print_json(result)
    elif args.command in ('promote', 'reject'):
        require(args.actor.strip() and args.reason.strip(), 'Approval identity and reason are required')
        raw = args.evidence.read_bytes()
        result = json.loads(raw)
        c, h = pair(client)
        require(result['schema_version'] == 1 and result['model_name'] == NAME and
                result['champion'] == identity(c) and result['challenger'] == identity(h), 'Stale or invalid evidence')
        d = decision(c, h, result['metrics'])
        require(d == result['decision'], 'Evidence decision mismatch')
        sha = hashlib.sha256(raw).hexdigest()
        if args.command == 'reject':
            event = dict(operation='reject', state='applied', actor=args.actor, reason=args.reason,
                         champion=identity(c), challenger=identity(h), evidence_sha256=sha, decision=d)
            print_json(event)
            if args.apply:
                audit(args.audit, event)
            else:
                print('Dry run. No audit record.')
        else:
            require(result['kind'] == 'evaluation', 'Historical report cannot authorize promotion')
            require(d['eligible'], 'Challenger is not eligible for promotion')
            require(digest(Path(result['cohort']['source'])) == result['cohort']['sha256'], 'Evaluation dataset changed')
            move(client, args, c, h, 'promote', sha)
    else:
        require(args.actor.strip() and args.reason.strip(), 'Actor and reason are required')
        c = by_alias(client, 'champion')
        require(c['version'] == args.expected_current, 'Unexpected current champion')
        h = by_alias(client, PREVIOUS if args.command == 'rollback' else 'challenger')
        require(h['version'] == args.to, 'Unexpected target version')
        move(client, args, c, h, args.command)


if __name__ == '__main__':
    main()
