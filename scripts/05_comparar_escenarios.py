"""Check paired predictions and quantify incremental input drift."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

profile = importlib.import_module('05_perfil_distribuciones')
KEY = ['PLAYER_ID', 'VALUATION_DATE']
SCENARIOS = ['historico', 'control_aleatorio', 'deriva_datos', 'deriva_concepto']
DECISIONS = ['clase_predicha', 'revision_prioritaria', 'alerta_heuristica']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load_json(path):
    return json.loads(path.read_text())


def digest(path):
    return profile.digest(path)


def read_period(source_path, source, pred_path, pred, s, p):
    require(all(s[k] == p[k] for k in ['lote', 'inicio', 'cierre']), 'Period mismatch')
    path = source_path.parent / s['entradas']
    target = pred_path.parent / p['predicciones']
    require(digest(path) == s['entradas_sha256'] and digest(target) == p['predicciones_sha256'], 'Artifact hash mismatch')
    with path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    cols = source['request_columns']
    require(all(set(r) == set(cols) for r in rows), 'Input schema mismatch')
    x = pd.DataFrame(rows, columns=cols)
    z = pd.read_csv(target, usecols=KEY + ['input_sha256', 'probabilidad', 'score_economico'] + DECISIONS,
                    dtype={'PLAYER_ID': 'int64', 'VALUATION_DATE': str}, float_precision='round_trip')
    require(len(x) == len(z) == p['n'] and not x.duplicated(KEY).any() and x[KEY].equals(z[KEY]), 'Invalid input/prediction keys')
    hashes = [hashlib.sha256(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest() for r in rows]
    require(hashes == z.input_sha256.tolist(), 'Request hash mismatch')
    return x, z


def compare(base, other, full):
    require(not other.duplicated(KEY).any(), 'Duplicate predictions')
    j = other.merge(base, on=KEY, how='left', suffixes=('', '_base'), validate='one_to_one', indicator=True)
    require(j._merge.eq('both').all(), 'Unexpected scenario request')
    if full:
        require(len(other) == len(base), 'Unexpected traffic reduction')
    require(j.input_sha256.eq(j.input_sha256_base).all(), 'Modified request')
    for c in DECISIONS:
        require(j[c].eq(j[c+'_base']).all(), f'Decision mismatch: {c}')
    np.testing.assert_allclose(j.probabilidad, j.probabilidad_base, atol=1e-10, rtol=0)
    np.testing.assert_allclose(j.score_economico, j.score_economico_base, atol=1e-7, rtol=1e-9)
    return float(abs(j.probabilidad - j.probabilidad_base).max())


def main(a):
    root = a.root
    srcs = {n: root / ('historico' if n == 'historico' else f'escenarios/{n}') / 'manifest.json' for n in SCENARIOS}
    preds = {n: root / f'predicciones_{n}/manifest.json' for n in SCENARIOS}
    sources = {n: load_json(p) for n, p in srcs.items()}
    predictions = {n: load_json(p) for n, p in preds.items()}
    ref = load_json(a.reference)
    hist = sources['historico']; hp = predictions['historico']
    require(ref['source_manifest_sha256'] == digest(srcs['historico']) and ref['prediction_manifest_sha256'] == digest(preds['historico']), 'Reference provenance mismatch')
    require(ref['dataset_sha256'] == hist['dataset_sha256'] and ref['epsilon'] == 1e-4, 'Reference dataset or PSI mismatch')
    specs = ref['features']; features = list(specs)
    require(set(features) == set(hist['request_columns']) - set(KEY), 'Feature contract mismatch')
    for n in SCENARIOS:
        s, p = sources[n], predictions[n]
        require(s['escenario'] == p['scenario'] == n and p['source_manifest_sha256'] == digest(srcs[n]), 'Scenario provenance mismatch')
        require(s['dataset_sha256'] == p['dataset_sha256'] == hist['dataset_sha256'], 'Dataset mismatch')
        require(s['request_columns'] == hist['request_columns'] and p['model'] == hp['model'], 'Model or request contract mismatch')
        require(len(s['lotes']) == len(p['periods']) == len(hist['lotes']), 'Incomplete campaign')
        if n != 'historico':
            require(s['parent_manifest_sha256'] == digest(srcs['historico']), 'Parent manifest mismatch')
    rows, checks = [], []
    for i, period in enumerate(hist['lotes']):
        q = period['lote']; quarter = q[-1]
        x0, z0 = read_period(srcs['historico'], hist, preds['historico'], hp, period, hp['periods'][i])
        c0 = {c: profile.counts(x0[c], specs[c]) for c in features}
        for n in SCENARIOS:
            s, p = sources[n]['lotes'][i], predictions[n]['periods'][i]
            require(all(s[k] == period[k] for k in ['lote', 'inicio', 'cierre']), 'Scenario periods differ')
            full = n in ('historico', 'deriva_concepto') or q != '2024Q2'
            if full:
                require(s['entradas_sha256'] == period['entradas_sha256'], 'Unchanged input file differs')
            x, z = (x0, z0) if n == 'historico' else read_period(srcs[n], sources[n], preds[n], predictions[n], s, p)
            delta = compare(z0, z, full)
            if not full:
                require(len(x) == round(len(x0)*.25), 'Unexpected sample size')
            checks.append(dict(escenario=n, lote=q, n=len(x), max_delta_p=delta, decisiones_distintas=0, mayores30=float(x.EDAD.gt(30).mean())))
            for c in features:
                obs = profile.counts(x[c], specs[c]); baseline = c0[c]
                r = dict(escenario=n, lote=q, feature=c, n=len(x), psi_vs_historico=profile.psi(baseline, obs))
                for name in ['train_global', f'train_Q{quarter}', f'traffic_Q{quarter}']:
                    b = np.asarray(ref['references'][name][c])
                    r['psi_'+name.split('_')[0]+('_estacional' if name != 'train_global' else '_global')] = profile.psi(b, obs)
                if full:
                    require(np.array_equal(obs, baseline), 'Unchanged feature distribution differs')
                rows.append(r)
    detail = pd.DataFrame(rows); audit = pd.DataFrame(checks)
    # Use evaluator outputs, not a new fit or new scores.
    cohort, temporal = [], []
    for n in SCENARIOS:
        folder = a.metrics if n == 'historico' else a.metrics/'escenarios'/n
        for filename, dest in [('05_desempeno_cohortes.csv', cohort), ('05_desempeno_temporal.csv', temporal)]:
            d = pd.read_csv(folder/filename)
            d = d[d.politica.eq('priorizacion')].copy()
            if dest is temporal:
                d = d[d.ventana.eq('acumuladas')].copy()
            d.insert(0, 'escenario', n); dest.append(d)
    a.out.mkdir(parents=True, exist_ok=True)
    detail.to_csv(a.out/'05_psi_escenarios.csv', index=False)
    audit.to_csv(a.out/'05_equivalencia_escenarios.csv', index=False)
    pd.concat(cohort, ignore_index=True).to_csv(a.out/'05_cohortes_escenarios.csv', index=False)
    pd.concat(temporal, ignore_index=True).to_csv(a.out/'05_temporal_escenarios.csv', index=False)
    print('Paired requests and decisions: OK; max probability delta:', audit.max_delta_p.max())
    print('\n2024Q2 incremental PSI (top 5 per scenario):')
    top = detail[detail.lote.eq('2024Q2')].sort_values('psi_vs_historico', ascending=False).groupby('escenario', sort=False).head(5)
    print(top[['escenario','feature','psi_vs_historico']].to_string(index=False))
    print('\nMature cohorts:')
    print(pd.concat(cohort).pivot(index='lote_prediccion',columns='escenario',values='roc_auc').to_string())
    print('No inference, fitting, or Registry changes.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('data/simulacion'))
    p.add_argument('--reference', type=Path, default=Path('outputs/csvs/05_referencia_distribuciones.json'))
    p.add_argument('--metrics', type=Path, default=Path('outputs/csvs'))
    p.add_argument('--out', type=Path, default=Path('outputs/csvs'))
    main(p.parse_args())
