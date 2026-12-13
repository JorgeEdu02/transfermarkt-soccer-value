"""Prepare quarterly inference requests and delayed outcome releases."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.seleccion import columnas_X, NUMERICAS_COMPLETAS, YA_LISTAS, CATEGORICAS
from src.config import OBJETIVO

KEYS = ['PLAYER_ID', 'VALUATION_DATE']
FEATURES = columnas_X(False)
INPUTS = FEATURES + KEYS + ['MARKET_VALUE_IN_EUR', 'MINUTOS_180D', 'MINUTOS_180D_ANTERIORES']
OUTCOMES = KEYS + ['FECHA_MADUREZ', 'FUT_FECHA', 'FUT_VALOR_EUR', OBJETIVO]
READ = INPUTS + ['FECHA_MADUREZ', 'FUT_FECHA', 'FUT_VALOR_EUR', OBJETIVO, 'ESTADO_ETIQUETA']
DATES = ['VALUATION_DATE', 'FECHA_MADUREZ', 'FUT_FECHA']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_snapshot(path, protocol):
    require(sha256(path) == protocol['sha256_dataset'], 'Snapshot hash mismatch')
    require(len(INPUTS) == len(set(INPUTS)) == 54, 'Unexpected CORE request contract')
    d = pd.read_csv(path, usecols=READ, dtype={c: 'string' for c in CATEGORICAS},
                    parse_dates=DATES, float_precision='round_trip', low_memory=False)
    start, end = pd.Timestamp(protocol['corte']), pd.Timestamp(protocol['snapshot'])
    require(not d[KEYS + ['FECHA_MADUREZ', 'ESTADO_ETIQUETA']].isna().any().any(), 'Missing keys or maturity metadata')
    require(not d.duplicated(KEYS).any(), 'Duplicate player-date keys')
    require(d.FECHA_MADUREZ.eq(d.VALUATION_DATE + pd.DateOffset(months=12) + pd.Timedelta(days=90)).all(), 'Invalid maturity date')
    require(d.VALUATION_DATE.le(end).all(), 'Valuation after snapshot')
    d = d.loc[d.VALUATION_DATE.between(start, end)].sort_values(['VALUATION_DATE', 'PLAYER_ID']).reset_index(drop=True)
    require(not d.empty, 'No production observations')
    require(not d[NUMERICAS_COMPLETAS + YA_LISTAS].isna().any().any(), 'Unexpected missing CORE values')
    numeric = [c for c in INPUTS if c not in CATEGORICAS + ['VALUATION_DATE']]
    for c in numeric:
        d[c] = pd.to_numeric(d[c], errors='raise')
        require(not np.isinf(d[c].to_numpy(dtype=float, na_value=np.nan)).any(), f'Nonfinite input: {c}')
    require(d.PLAYER_ID.mod(1).eq(0).all(), 'Noninteger player ID')
    d['PLAYER_ID'] = d.PLAYER_ID.astype('int64')
    require(d.MARKET_VALUE_IN_EUR.gt(0).all() and d.MARKET_VALUE_IN_EUR.notna().all(), 'Invalid market value')
    require(d[YA_LISTAS].isin([0, 1]).all().all(), 'Invalid binary features')
    definite = d.ESTADO_ETIQUETA.eq('etiquetada')
    mature = d.FECHA_MADUREZ.le(end)
    require(not (definite & ~mature).any(), 'Premature definitive label')
    require(d.loc[mature & ~definite, OBJETIVO].isna().all(), 'Unexpected mature nondefinitive target')
    y = d.loc[definite]
    require(y[OBJETIVO].isin([0, 1]).all(), 'Invalid definitive target')
    require(y.FUT_FECHA.notna().all() and y.FUT_VALOR_EUR.notna().all(), 'Missing definitive outcome')
    require(np.isfinite(y.FUT_VALOR_EUR).all() and y.FUT_VALOR_EUR.ge(0).all(), 'Invalid future value')
    lower = y.VALUATION_DATE + pd.DateOffset(months=12) - pd.Timedelta(days=90)
    require((y.FUT_FECHA.ge(lower) & y.FUT_FECHA.le(y.FECHA_MADUREZ) & y.FUT_FECHA.gt(y.VALUATION_DATE)).all(), 'Outcome outside target window')
    require(y[OBJETIVO].eq((100*y.FUT_VALOR_EUR <= 70*y.MARKET_VALUE_IN_EUR).astype(int)).all(), 'Outcome inconsistent with target')
    return d, start, end


def write_requests(d, path):
    # Preserve full floating-point precision and encode missing values as JSON null.
    rows = d[INPUTS].copy()
    rows['VALUATION_DATE'] = rows.VALUATION_DATE.dt.strftime('%Y-%m-%d')
    rows = rows.astype(object).where(rows.notna(), None)
    with path.open('w', encoding='utf-8') as f:
        for values in rows.itertuples(index=False, name=None):
            f.write(json.dumps(dict(zip(INPUTS, values)), ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')


def prepare(d, start, end, root, digest):
    (root / 'entradas').mkdir(parents=True)
    (root / 'resultados').mkdir()
    periods = pd.period_range(start, end, freq='Q')
    previous = start - pd.Timedelta(days=1)
    cohort = d.VALUATION_DATE.dt.to_period('Q')
    definite = d.ESTADO_ETIQUETA.eq('etiquetada')
    records = []
    audit = []
    for period in periods:
        a = max(start, period.start_time.normalize())
        b = min(end, period.end_time.normalize())
        current = cohort.eq(period)
        received = d.VALUATION_DATE.le(b)
        mature = received & d.FECHA_MADUREZ.le(b)
        released = mature & d.FECHA_MADUREZ.gt(previous)
        input_path = root / 'entradas' / f'{period}.jsonl'
        result_path = root / 'resultados' / f'{period}.csv'
        write_requests(d.loc[current], input_path)
        outcomes = d.loc[released, OUTCOMES].copy()
        # Do not expose retrospective reasons for missing outcomes.
        known = definite.loc[released]
        outcomes['estado_resultado'] = np.where(known, 'etiquetada', 'desconocida')
        outcomes.loc[~known, ['FUT_FECHA']] = pd.NaT
        outcomes.loc[~known, ['FUT_VALOR_EUR', OBJETIVO]] = np.nan
        outcomes.to_csv(result_path, index=False, date_format='%Y-%m-%d')
        require(outcomes.FECHA_MADUREZ.le(b).all(), 'Premature release')
        records.append(dict(lote=str(period), inicio=str(a.date()), cierre=str(b.date()),
                            entradas=str(input_path.relative_to(root)), entradas_sha256=sha256(input_path),
                            resultados=str(result_path.relative_to(root)), resultados_sha256=sha256(result_path)))
        audit.append(dict(lote=str(period), inicio=str(a.date()), cierre=str(b.date()),
                          nuevas=int(current.sum()), acumuladas=int(received.sum()),
                          maduras_nuevas=int(released.sum()), maduras_acumuladas=int(mature.sum()),
                          etiquetas_nuevas=int((released & definite).sum()),
                          etiquetas_acumuladas=int((mature & definite).sum()),
                          maduras_sin_etiqueta=int((mature & ~definite).sum()),
                          pendientes_madurez=int((received & ~mature).sum())))
        previous = b
    report = pd.DataFrame(audit)
    require(report.nuevas.sum() == len(d), 'Lost or duplicated requests')
    require(report.etiquetas_nuevas.sum() == definite.sum(), 'Lost or duplicated labels')
    require(report.maduras_nuevas.sum() == d.FECHA_MADUREZ.le(end).sum(), 'Lost or duplicated maturity events')
    manifest = dict(schema_version=1, source_kind='pset3_dataset_08', dataset_sha256=digest,
                    inicio=str(start.date()), snapshot=str(end.date()), escenario='historico',
                    feature_set='CORE', request_columns=INPUTS, lotes=records)
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--out', type=Path, default=Path('data/simulacion/historico'))
    parser.add_argument('--report', type=Path, default=Path('outputs/csvs/05_lotes_preparados.csv'))
    parser.add_argument('--inventory', type=Path, default=Path('outputs/csvs/05_inventario_trimestral.csv'))
    args = parser.parse_args()
    require(not args.out.exists(), f'Output already exists: {args.out}; choose a new --out')
    processed = args.reference / 'data/processed'
    protocol = json.loads((processed / '09_protocolo.json').read_text())
    d, start, end = read_snapshot(processed / '08_dataset_modelo.csv', protocol)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.preparando-', dir=args.out.parent))
    try:
        report = prepare(d, start, end, stage, protocol['sha256_dataset'])
        if args.inventory.exists():
            inv = pd.read_csv(args.inventory)
            cols = [c for c in report.columns if c in inv.columns]
            pd.testing.assert_frame_equal(report[cols], inv[cols], check_dtype=False)
            print('Quarterly inventory comparison: OK')
        stage.rename(args.out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, index=False)
    print(report.to_string(index=False))
    print('Manifest:', args.out / 'manifest.json')
    print('Requests:', int(report.nuevas.sum()), '| Definitive labels released:', int(report.etiquetas_nuevas.sum()))
    print('No inference, fitting, or Registry changes.')


if __name__ == '__main__':
    main()
