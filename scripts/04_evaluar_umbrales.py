"""Evaluate individual thresholds using the frozen PSet3 OOF predictions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import regla
from src.metricas import evaluar_alertas, evaluar_scores, reduccion_no_alertada
from src.validacion import sha256, ANIOS_CV, CLAVES, indices_cv
from src.config import OBJETIVO

MODELOS = {
    'random_forest_CORE_023_sin_balanceo': 'tuning/random_forest_CORE_023_{year}.npz',
    'hgb_CORE_default': 'candidatos/hgb_CORE_{year}.npz',
}


def exigir(cond, msg):
    if not cond:
        raise ValueError(msg)


def umbral_capacidad(scores, k):
    # Keep ties together; prefer fewer alerts when distances match.
    values, counts = np.unique(scores, return_counts=True)
    thresholds = np.r_[np.nextafter(values[-1], np.inf), values[::-1]]
    alerts = np.r_[0, np.cumsum(counts[::-1])]
    return float(thresholds[np.argmin(np.abs(alerts - k))])


def umbral_f2(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    den = 4 * precision[:-1] + recall[:-1]
    f2 = np.divide(5 * precision[:-1] * recall[:-1], den,
                   out=np.zeros_like(den), where=den > 0)
    # Highest threshold on ties.
    return float(thresholds[np.flatnonzero(f2 == f2.max())[-1]])


def cargar(root):
    data = root / 'data/processed'
    protocol = json.loads((data / '09_protocolo.json').read_text())
    for name, key in [('08_dataset_modelo.csv', 'sha256_dataset'),
                      ('09_split_manifest.csv', 'sha256_split'),
                      ('09_cv_manifest.csv', 'sha256_cv')]:
        exigir(sha256(data / name) == protocol[key], f'Hash mismatch: {name}')
    cols = CLAVES + [OBJETIVO, 'FECHA_MADUREZ', 'ESTADO_ETIQUETA',
                    'MARKET_VALUE_IN_EUR', 'FUT_VALOR_EUR', 'EDAD',
                    'MINUTOS_180D', 'MINUTOS_180D_ANTERIORES']
    d = pd.read_csv(data / '08_dataset_modelo.csv', usecols=cols,
                    parse_dates=['VALUATION_DATE', 'FECHA_MADUREZ'])
    split = pd.read_csv(data / '09_split_manifest.csv', parse_dates=['VALUATION_DATE'])
    cv = pd.read_csv(data / '09_cv_manifest.csv', parse_dates=['VALUATION_DATE'])
    exigir(d[CLAVES].equals(split[CLAVES]), 'Split keys mismatch')
    train = d.loc[split.split.eq('train')].reset_index(drop=True)
    exigir(train[CLAVES].equals(cv[CLAVES]), 'CV keys mismatch')
    exigir(train.ESTADO_ETIQUETA.eq('etiquetada').all(), 'Non-final labels')
    return train, indices_cv(cv)


def main(root, out):
    train, folds = cargar(root)
    audit = pd.read_csv(root / 'outputs/csvs/14_auditoria_oof.csv')
    historical = pd.read_csv(root / 'outputs/csvs/14_folds.csv')
    rows, thresholds = [], []
    for model, pattern in MODELOS.items():
        parts = []
        for year, (it, iv) in zip(ANIOS_CV, folds):
            path = root / 'outputs/artifacts' / pattern.format(year=year)
            expected = audit.loc[audit.id.eq(model) & audit.fold.eq(year)].iloc[0]
            exigir(sha256(path) == expected.sha256_scores, f'OOF hash mismatch: {path}')
            with np.load(path, allow_pickle=False) as z:
                exigir(np.array_equal(z['indices'], iv), f'OOF indices mismatch: {path}')
                p = z['scores'].astype(float)
            exigir(len(p) == len(iv) == expected.n and np.isfinite(p).all()
                    and ((p >= 0) & (p <= 1)).all(), 'Invalid OOF scores')
            d = train.iloc[iv].copy()
            exigir(train.FECHA_MADUREZ.iloc[it].max() < d.VALUATION_DATE.min(), 'Invalid purge')
            actual = evaluar_scores(d[OBJETIVO].astype(int), p)
            old = historical.loc[historical.id.eq(model) & historical.fold.eq(year)].iloc[0]
            for key, value in actual.items():
                np.testing.assert_allclose(value, old[key], rtol=1e-7, atol=1e-8)
            d['p'] = p
            d['score'] = p * d.MARKET_VALUE_IN_EUR
            d['heuristica'] = regla(d)
            d['fold'] = year
            parts.append(d)
        oof = pd.concat(parts, ignore_index=True)
        exigir(not oof.duplicated(CLAVES).any(), 'Duplicate OOF keys')
        k = int(oof.heuristica.sum())
        first = oof.loc[oof.fold.eq(2018)]
        policies = [
            ('prob_05', 'p', 0.5, 'none'),
            ('prob_f2_oof', 'p', umbral_f2(oof[OBJETIVO].astype(int), oof.p), '2018-2021'),
            ('prob_capacidad_oof', 'p', umbral_capacidad(oof.p, k), '2018-2021'),
            ('economica_oof', 'score', umbral_capacidad(oof.score, k), '2018-2021'),
            ('economica_2018', 'score', umbral_capacidad(first.score, int(first.heuristica.sum())), '2018'),
        ]
        for policy, col, threshold, calibration in policies:
            thresholds.append(dict(modelo=model, politica=policy, umbral=threshold,
                                   calibracion=calibration))
            for year, d in oof.groupby('fold'):
                y = d[OBJETIVO].astype(int).to_numpy()
                v, f = d.MARKET_VALUE_IN_EUR, d.FUT_VALOR_EUR
                ref = evaluar_alertas(y, d.heuristica, v, f)
                a = (d[col] >= threshold).astype(int)
                m = evaluar_alertas(y, a, v, f)
                rows.append(dict(modelo=model, politica=policy, fold=year, n=len(d),
                                 calibracion=calibration, umbral=threshold,
                                 n_alertas_heuristica=ref['n_alertas'],
                                 tasa_heuristica=ref['tasa_alertas'],
                                 diferencia_tasa=m['tasa_alertas']-ref['tasa_alertas'],
                                 perdida_heuristica=ref['perdida_valor_no_alertada_eur'],
                                 reduccion_no_alertada=reduccion_no_alertada(
                                     m['perdida_valor_no_alertada_eur'], ref['perdida_valor_no_alertada_eur']), **m))
    r = pd.DataFrame(rows)
    s = r.groupby(['modelo', 'politica'], sort=False).agg(
        recall=('recall', 'mean'), precision=('precision', 'mean'), f2=('f2', 'mean'),
        alertas=('n_alertas', 'sum'), alertas_heuristica=('n_alertas_heuristica', 'sum'),
        reduccion_media=('reduccion_no_alertada', 'mean'), sd_reduccion=('reduccion_no_alertada', 'std'),
        cobertura_media=('cobertura_monetaria', 'mean')).reset_index()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(thresholds).to_csv(out / '04_umbrales_candidatos.csv', index=False)
    r.to_csv(out / '04_umbrales_folds.csv', index=False)
    s.to_csv(out / '04_umbrales_resumen.csv', index=False)
    print(pd.DataFrame(thresholds).to_string(index=False))
    print(s.to_string(index=False))
    print('\n2019-2021, fixed economic threshold calibrated on 2018 (no labels used):')
    print(r.loc[r.politica.eq('economica_2018') & r.fold.gt(2018),
                ['modelo','fold','tasa_alertas','tasa_heuristica','reduccion_no_alertada']].to_string(index=False))
    print('OOF checks: OK. No fit, holdout evaluation or Registry changes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pset3', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/csvs'))
    args = parser.parse_args()
    main(args.pset3.resolve(), args.out)
