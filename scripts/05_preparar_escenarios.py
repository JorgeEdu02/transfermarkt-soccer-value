"""Build independent synthetic shift scenarios from the immutable historical replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

KEY = ['PLAYER_ID', 'VALUATION_DATE']
Y = 'TARGET_CAIDA30_12M'
V = 'MARKET_VALUE_IN_EUR'
F = 'FUT_VALOR_EUR'
SEED = 42
DATA_PERIOD = '2024Q2'
DATA_FRACTION = .25
OLDER_WEIGHT = 10.
CONCEPT_FRACTION = .45
FUTURE_FACTOR = .5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def uniform(player):
    h = hashlib.sha256(f'{SEED}:concept:{player}'.encode()).digest()
    return int.from_bytes(h[:8], 'big') / 2**64


def read_requests(path, spec, fields):
    require(digest(path) == spec['entradas_sha256'], f'Input hash mismatch: {path}')
    with path.open(encoding='utf-8') as f:
        lines = f.readlines()
    rows = [json.loads(line) for line in lines]
    require(all(set(r) == set(fields) for r in rows), 'Request contract mismatch')
    keys = [(r['PLAYER_ID'], r['VALUATION_DATE']) for r in rows]
    require(len(set(keys)) == len(keys) and len(keys)>0, 'Duplicate or empty requests')
    require(all(spec['inicio'] <= k[1] <= spec['cierre'] for k in keys), 'Request outside period')
    return lines, rows, keys


def build(source, stage, final):
    m = json.loads(source.read_text())
    require(m['schema_version']==1 and m['escenario']=='historico', 'Expected historical manifest')
    fields = m['request_columns']
    require(len(fields)==len(set(fields))==54 and all(c in fields for c in KEY+[V,'EDAD']), 'Unexpected input schema')
    periods = m['lotes']
    require(len(periods)>=8 and DATA_PERIOD in [s['lote'] for s in periods], 'Missing periods')
    require(periods==sorted(periods,key=lambda s:s['inicio']), 'Unordered periods')
    names = ['deriva_datos','deriva_concepto','control_aleatorio']
    manifests = {n:{**m,'escenario':n,'lotes':[], 'source_kind':'synthetic_scenario_from_pset3_dataset_08',
                    'parent_manifest_sha256':digest(source)} for n in names}
    manifests[names[0]]['intervention'] = dict(period=DATA_PERIOD, fraction=DATA_FRACTION, older_weight=OLDER_WEIGHT, age_gt=30, seed=SEED)
    manifests[names[1]]['intervention'] = dict(first_observed_age_lt=25, player_fraction=CONCEPT_FRACTION, future_value_factor=FUTURE_FACTOR, seed=SEED, note='Synthetic outcome shock; historical input trajectories remain fixed')
    manifests[names[2]]['intervention'] = dict(period=DATA_PERIOD, fraction=DATA_FRACTION, seed=SEED, sampling='uniform_without_replacement')
    for n in names:
        for sub in ['entradas','resultados']:
            (stage/n/sub).mkdir(parents=True, exist_ok=True)
    seen={}; excluded=set(); excluded_control=set(); first_age={}; counts=[]
    def reference(path, n):
        return os.path.relpath(path.resolve(), (final/n).resolve())
    for s in periods:
        q=s['lote']; p=source.parent/s['entradas']
        lines, rows, keys=read_requests(p,s,fields)
        require(not set(keys).intersection(seen), 'Duplicate request across periods')
        for r,k in zip(rows,keys):
            value=float(r[V]); age=float(r['EDAD'])
            require(np.isfinite(value) and value>0 and np.isfinite(age), 'Invalid value or age')
            seen[k]=value
            # Requests are sorted by date; keep earliest observed age per player.
            if k[0] not in first_age or k[1]<first_age[k[0]][0]:
                first_age[k[0]]=(k[1],age)
        old=np.array([r['EDAD']>30 for r in rows],dtype=bool)
        idx=np.arange(len(rows)); selected=idx; control=idx
        if q==DATA_PERIOD:
            w=np.where(old,OLDER_WEIGHT,1.); rng=np.random.default_rng(SEED)
            selected=np.sort(rng.choice(idx,size=max(1,round(len(idx)*DATA_FRACTION)),replace=False,p=w/w.sum()))
            excluded.update(keys[i] for i in np.setdiff1d(idx,selected))
            control=np.sort(np.random.default_rng(SEED).choice(idx,size=len(selected),replace=False))
            excluded_control.update(keys[i] for i in np.setdiff1d(idx,control))
        for n in names:
            item=dict(s)
            if n in (names[0],names[2]) and q==DATA_PERIOD:
                dest=stage/n/'entradas'/f'{q}.jsonl'
                with dest.open('w',encoding='utf-8') as f:
                    f.writelines(lines[i] for i in (selected if n==names[0] else control))
                item.update(entradas=f'entradas/{q}.jsonl',entradas_sha256=digest(dest))
            else:
                item['entradas']=reference(p,n)
            manifests[n]['lotes'].append(item)
        counts.append(dict(lote=q,n_historico=len(rows),n_deriva_datos=len(selected),
                           n_control_aleatorio=len(control), mayores30_historico=float(old.mean()),
                           mayores30_deriva_datos=float(old[selected].mean()),
                           mayores30_control_aleatorio=float(old[control].mean())))
    affected={p for p,(_,age) in first_age.items() if age<25 and uniform(p)<CONCEPT_FRACTION}
    released=set(); audit=[]
    for i,s in enumerate(periods):
        q=s['lote']; path=source.parent/s['resultados']
        require(digest(path)==s['resultados_sha256'], f'Outcome hash mismatch: {path}')
        d=pd.read_csv(path,dtype={'PLAYER_ID':'int64','VALUATION_DATE':str,F:float,Y:float},float_precision='round_trip')
        keys=list(d[KEY].itertuples(index=False,name=None))
        require(len(set(keys))==len(keys) and not set(keys).intersection(released) and all(k in seen for k in keys), 'Invalid outcome keys')
        released.update(keys)
        dates=pd.to_datetime(d.FECHA_MADUREZ)
        require(dates.between(s['inicio'],s['cierre']).all(), 'Outcome outside release period')
        require(dates.eq(pd.to_datetime(d.VALUATION_DATE)+pd.DateOffset(months=12)+pd.Timedelta(days=90)).all(), 'Invalid maturity')
        known=d.estado_resultado.eq('etiquetada')
        require(d.estado_resultado.isin(['etiquetada','desconocida']).all() and d.loc[known,Y].isin([0,1]).all(), 'Invalid outcome states')
        values=pd.Series([seen[k] for k in keys],index=d.index,dtype=float)
        require(d.loc[known,Y].eq((100*d.loc[known,F]<=70*values[known]).astype(int)).all(), 'Original target mismatch')
        keep=np.array([k not in excluded for k in keys],dtype=bool)
        data=d.loc[keep].copy()
        keep_control=np.array([k not in excluded_control for k in keys],dtype=bool)
        control=d.loc[keep_control].copy()
        concept=d.copy(); shock=known & d.PLAYER_ID.isin(affected)
        concept.loc[shock,F] = d.loc[shock,F]*FUTURE_FACTOR
        concept.loc[known,Y]=(100*concept.loc[known,F]<=70*values[known]).astype(int)
        require(concept.loc[known,Y].ge(d.loc[known,Y]).all(), 'Shock decreased target')
        require(concept.loc[~known,[F,Y]].isna().all().all(), 'Unknown outcomes modified')
        for n,frame,changed in [(names[0],data,not keep.all()),(names[1],concept,bool(shock.any())),
                                (names[2],control,not keep_control.all())]:
            item=manifests[n]['lotes'][i]
            if changed:
                dest=stage/n/'resultados'/f'{q}.csv'; frame.to_csv(dest,index=False)
                item.update(resultados=f'resultados/{q}.csv',resultados_sha256=digest(dest))
            else:
                item['resultados']=reference(path,n)
        audit.append(dict(lote_liberacion=q,maduras=len(d),etiquetadas=int(known.sum()),
                          descartadas_datos=int((~keep).sum()),descartadas_control=int((~keep_control).sum()),
                          valoraciones_alteradas=int(shock.sum()),
                          nuevos_positivos=int((concept[Y].eq(1)&d[Y].eq(0)).sum()),
                          positivos_originales=int(d[Y].eq(1).sum()),positivos_concepto=int(concept[Y].eq(1).sum())))
    require(len(excluded)>0 and len(excluded)==len(excluded_control), 'Invalid traffic/control intervention')
    require(sum(r['nuevos_positivos'] for r in audit)>0, 'No concept intervention')
    for n in names:
        (stage/n/'manifest.json').write_text(json.dumps(manifests[n],indent=2,allow_nan=False)+'\n')
    return pd.DataFrame(counts),pd.DataFrame(audit)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('data/simulacion/historico/manifest.json'))
    p.add_argument('--out',type=Path,default=Path('data/simulacion/escenarios'))
    p.add_argument('--reports',type=Path,default=Path('outputs/csvs'))
    a=p.parse_args(); require(not a.out.exists(), f'Output already exists: {a.out}')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.scenarios-',dir=a.out.parent))
    try:
        traffic,outcomes=build(a.source,stage,a.out)
        stage.rename(a.out)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    a.reports.mkdir(parents=True,exist_ok=True)
    traffic.to_csv(a.reports/'05_escenario_datos.csv',index=False)
    outcomes.to_csv(a.reports/'05_escenario_concepto.csv',index=False)
    print(traffic.to_string(index=False)); print(outcomes.to_string(index=False))
    print('Synthetic scenarios only; original inputs/outcomes unchanged. No inference, fitting or Registry changes.')


if __name__=='__main__':
    main()
