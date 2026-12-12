"""Freeze OOF thresholds and assess them on the historical PSet3 holdout."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import regla
from src.config import OBJETIVO
from src.metricas import evaluar_alertas, evaluar_scores, reduccion_no_alertada
from src.validacion import CLAVES, sha256

MODELS = {'1': 'random_forest_CORE_023_sin_balanceo', '2': 'hgb_CORE_default'}
NAME = 'transfermarkt-depreciacion-modelo'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main(root, out, config):
    candidates = pd.read_csv(out / '04_umbrales_candidatos.csv', float_precision='round_trip')
    folds = pd.read_csv(out / '04_umbrales_folds.csv', float_precision='round_trip')
    policy = {'schema_version': 1, 'model_name': NAME, 'calibration': 'OOF 2018-2021',
              'comparison': '>=', 'economic_score': 'p * MARKET_VALUE_IN_EUR', 'versions': {}}
    for version, model in MODELS.items():
        c = candidates[candidates.modelo.eq(model)].set_index('politica')
        r = folds[folds.modelo.eq(model) & folds.politica.eq('economica_oof')]
        require(set(r.fold) == {2018, 2019, 2020, 2021} and len(r) == 4, 'Invalid CV folds')
        p, s = (float(c.loc[k, 'umbral']) for k in ('prob_capacidad_oof', 'economica_oof'))
        sd = float(r.reduccion_no_alertada.std(ddof=1))
        require(0 <= p <= 1 and np.isfinite(s) and s >= 0 and np.isfinite(sd), 'Invalid policy')
        policy['versions'][version] = dict(model_id=model, probability_threshold=p,
                                           economic_threshold_eur=s, cv_reduction_sd=sd)
    config.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(policy, indent=2, allow_nan=False) + '\n'
    if config.exists():
        require(json.loads(config.read_text()) == policy, 'Frozen policy differs; do not overwrite')
    else:
        config.write_text(serialized)
    # Read holdout only after freezing the policy.
    data = root / 'data/processed'
    protocol = json.loads((data / '09_protocolo.json').read_text())
    for name, key in [('08_dataset_modelo.csv', 'sha256_dataset'), ('09_split_manifest.csv', 'sha256_split')]:
        require(sha256(data / name) == protocol[key], f'Hash mismatch: {name}')
    cols = CLAVES + [OBJETIVO, 'ESTADO_ETIQUETA', 'MARKET_VALUE_IN_EUR', 'FUT_VALOR_EUR',
                     'EDAD', 'MINUTOS_180D', 'MINUTOS_180D_ANTERIORES']
    d = pd.read_csv(data / '08_dataset_modelo.csv', usecols=cols, parse_dates=['VALUATION_DATE'])
    split = pd.read_csv(data / '09_split_manifest.csv', parse_dates=['VALUATION_DATE'])
    require(d[CLAVES].equals(split[CLAVES]), 'Split keys mismatch')
    test = d.loc[split.split.eq('test')].reset_index(drop=True)
    require(len(test) == 63083 and test.ESTADO_ETIQUETA.eq('etiquetada').all(), 'Unexpected holdout')
    y = test[OBJETIVO].astype(int).to_numpy()
    v, f = test.MARKET_VALUE_IN_EUR.to_numpy(), test.FUT_VALOR_EUR.to_numpy()
    ref = regla(test)
    baseline = evaluar_alertas(y, ref, v, f)
    old = pd.read_csv(root / 'outputs/csvs/15_resumen.csv').set_index('id')
    final = root / 'outputs/artifacts/final'
    rows = []
    for version, settings in policy['versions'].items():
        model = settings['model_id']
        path = final / f'{model}.scores.npz'
        meta = json.loads((final / f'{model}.predict.json').read_text())
        require(sha256(path) == meta['sha256_scores'], 'Holdout score hash mismatch')
        with np.load(path, allow_pickle=False) as z:
            require(np.array_equal(z['player_id'], test.PLAYER_ID.to_numpy()), 'Player mismatch')
            dates = test.VALUATION_DATE.astype('datetime64[us]').astype('int64').to_numpy()
            require(np.array_equal(z['date'], dates), 'Date mismatch')
            require(str(z['sha256_modelo']) == meta['sha256_modelo'], 'Model hash mismatch')
            p = z['scores'].astype(float)
        require(p.shape == y.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), 'Invalid probabilities')
        metrics = evaluar_scores(y, p)
        for key, value in metrics.items():
            np.testing.assert_allclose(value, old.loc[model, key], rtol=0, atol=1e-7)
        for name, score, threshold in [('clasificacion', p, settings['probability_threshold']),
                                       ('priorizacion', p*v, settings['economic_threshold_eur'])]:
            a = (score >= threshold).astype(int)
            m = evaluar_alertas(y, a, v, f)
            tn, fp, fn, tp = confusion_matrix(y, a, labels=[0, 1]).ravel()
            rows.append(dict(version=version, modelo=model, politica=name, umbral=threshold, n=len(y),
                             **metrics, **m, tn=tn, fp=fp, fn=fn, tp=tp,
                             n_alertas_heuristica=baseline['n_alertas'], tasa_heuristica=baseline['tasa_alertas'],
                             diferencia_tasa=m['tasa_alertas']-baseline['tasa_alertas'],
                             perdida_heuristica=baseline['perdida_valor_no_alertada_eur'],
                             reduccion_no_alertada=reduccion_no_alertada(m['perdida_valor_no_alertada_eur'], baseline['perdida_valor_no_alertada_eur'])))
    result = pd.DataFrame(rows)
    result.to_csv(out / '04_politica_individual_holdout.csv', index=False)
    print(result[['version', 'politica', 'umbral', 'precision', 'recall', 'f1', 'f2', 'n_alertas', 'n_alertas_heuristica', 'diferencia_tasa', 'reduccion_no_alertada']].to_string(index=False))
    print('Frozen OOF policy:', config)
    print('Historical holdout verified. No fit or Registry changes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pset3', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/csvs'))
    parser.add_argument('--config', type=Path, default=Path('config/politica_inicial.json'))
    args = parser.parse_args()
    main(args.pset3.resolve(), args.out, args.config)
