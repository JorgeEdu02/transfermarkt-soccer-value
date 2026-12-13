"""Inspect chronological traffic and delayed labels without fitting or predicting."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

KEYS = ['PLAYER_ID', 'VALUATION_DATE']
TARGET = 'TARGET_CAIDA30_12M'
COLS = KEYS + ['FECHA_MADUREZ', 'ESTADO_ETIQUETA', TARGET]


def inventory(d, start, end, freq):
    periods = pd.period_range(start, end, freq=freq)
    cohort = d.VALUATION_DATE.dt.to_period(freq)
    definitive = d.ESTADO_ETIQUETA.eq('etiquetada')
    rows = []
    previous = start - pd.Timedelta(days=1)
    for period in periods:
        a = max(start, period.start_time.normalize())
        b = min(end, period.end_time.normalize())
        current = cohort.eq(period)
        received = d.VALUATION_DATE.le(b)
        matured = received & d.FECHA_MADUREZ.le(b)
        available = matured & definitive
        newly = available & d.FECHA_MADUREZ.gt(previous)
        complete = [str(p) for p in periods if p <= period and
                    (cohort.eq(p)).any() and
                    d.loc[cohort.eq(p), 'FECHA_MADUREZ'].max() <= b]
        rows.append(dict(lote=str(period), inicio=a.date().isoformat(),
                         cierre=b.date().isoformat(), nuevas=int(current.sum()),
                         acumuladas=int(received.sum()),
                         maduras_acumuladas=int(matured.sum()),
                         etiquetas_nuevas=int(newly.sum()),
                         etiquetas_acumuladas=int(available.sum()),
                         maduras_sin_etiqueta=int((matured & ~definitive).sum()),
                         pendientes_madurez=int((received & ~matured).sum()),
                         lotes_completamente_maduros=len(complete),
                         ultimo_lote_maduro=complete[-1] if complete else ''))
        previous = b
    out = pd.DataFrame(rows)
    assert out.nuevas.sum() == len(d)
    assert out.etiquetas_nuevas.sum() == definitive.sum()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/csvs'))
    args = parser.parse_args()
    processed = args.reference / 'data/processed'
    path = processed / '08_dataset_modelo.csv'
    protocol = json.loads((processed / '09_protocolo.json').read_text())
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != protocol['sha256_dataset']:
        raise ValueError('Dataset hash differs from PSet3 protocol')
    start, end = pd.Timestamp(protocol['corte']), pd.Timestamp(protocol['snapshot'])
    d = pd.read_csv(path, usecols=COLS, parse_dates=['VALUATION_DATE', 'FECHA_MADUREZ'])
    if d[KEYS + ['FECHA_MADUREZ', 'ESTADO_ETIQUETA']].isna().any().any() or d.duplicated(KEYS).any():
        raise ValueError('Missing fields or duplicate keys')
    if not d.FECHA_MADUREZ.eq(d.VALUATION_DATE + pd.DateOffset(months=12) + pd.Timedelta(days=90)).all():
        raise ValueError('Invalid maturity dates')
    if d.VALUATION_DATE.gt(end).any():
        raise ValueError('Valuation after snapshot')
    definitive = d.ESTADO_ETIQUETA.eq('etiquetada')
    if (definitive & (d.FECHA_MADUREZ.gt(end) | ~d[TARGET].isin([0, 1]))).any():
        raise ValueError('Invalid definitive label')
    d = d.loc[d.VALUATION_DATE.between(start, end)].copy()
    if d.empty:
        raise ValueError('No production observations')
    args.out.mkdir(parents=True, exist_ok=True)
    for freq, name in [('M', 'mensual'), ('Q', 'trimestral')]:
        result = inventory(d, start, end, freq)
        result.to_csv(args.out / f'05_inventario_{name}.csv', index=False)
        print(f'\n{name.upper()}: {len(result)} calendar periods; {(result.nuevas > 0).sum()} nonempty')
        print(result.to_string(index=False))
    print('\nSnapshot label states (audit only; never an inference filter):')
    print(d.ESTADO_ETIQUETA.value_counts().to_string())
    print('\nProduction observations:', len(d))
    print('First valuation:', d.VALUATION_DATE.min().date())
    print('Last valuation:', d.VALUATION_DATE.max().date())
    first = d.loc[d.ESTADO_ETIQUETA.eq('etiquetada'), 'FECHA_MADUREZ'].min()
    print('First definitive label available:', first)
    print('Dataset hash and maturity checks: OK. No prediction or Registry changes.')


if __name__ == '__main__':
    main()
