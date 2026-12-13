"""Evaluate recorded predictions as outcomes become mature."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

KEY = ['PLAYER_ID', 'VALUATION_DATE']
Y = 'TARGET_CAIDA30_12M'
V = 'MARKET_VALUE_IN_EUR'
F = 'FUT_VALOR_EUR'
ACTIONS = {'clasificacion': 'clase_predicha', 'priorizacion': 'revision_prioritaria', 'heuristica': 'alerta_heuristica'}

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def read_csv(path, expected):
    require(digest(path) == expected, f'Hash mismatch: {path}')
    # Empty release CSVs must retain numeric dtypes as well.
    return pd.read_csv(path, float_precision='round_trip', dtype={
        'model_version': str, 'PLAYER_ID': 'int64',
        'VALUATION_DATE': str, F: 'float64', Y: 'float64',
    })

def ratio(a, b):
    return float(a / b) if b else np.nan

def metrics(d):
    k = d[d.estado_resultado.eq('etiquetada')]
    y = k[Y].to_numpy(int)
    p = k.probabilidad.to_numpy(float)
    n = len(k)
    pos = int(y.sum())
    loss = np.maximum(0, k[V].to_numpy(float)-k[F].to_numpy(float))*y
    baseline = float(loss[k.alerta_heuristica.to_numpy(int)==0].sum())
    out = dict(maduras=len(d), n=n, desconocidas=len(d)-n, positivos=pos,
               prevalencia=ratio(pos,n), roc_auc=roc_auc_score(y,p) if 0<pos<n else np.nan,
               average_precision=average_precision_score(y,p) if 0<pos<n else np.nan,
               brier=brier_score_loss(y,p) if n else np.nan,
               depreciacion_total_eur=float(loss.sum()), perdida_heuristica_eur=baseline)
    rows=[]
    for policy,col in ACTIONS.items():
        a=k[col].to_numpy(int)
        tp=int(((y==1)&(a==1)).sum()); fp=int(((y==0)&(a==1)).sum())
        fn=pos-tp; tn=n-pos-fp
        omitted=float(loss[a==0].sum())
        rows.append(dict(**out, politica=policy, tp=tp,fp=fp,fn=fn,tn=tn,
                         precision=ratio(tp,tp+fp),recall=ratio(tp,pos),
                         f1=ratio(2*tp,2*tp+fp+fn) if pos else np.nan,
                         f2=ratio(5*tp,5*tp+4*fn+fp) if pos else np.nan,
                         n_alertas=int(a.sum()), tasa_alertas=ratio(a.sum(),n),
                         n_alertas_heuristica=int(k.alerta_heuristica.sum()),
                         perdida_valor_no_alertada_eur=omitted,
                         cobertura_monetaria=1-omitted/loss.sum() if loss.sum()>0 else np.nan,
                         reduccion_no_alertada=1-omitted/baseline if baseline>0 else np.nan))
    return rows

def validate_release(d, lo, hi):
    require(not d[KEY+['FECHA_MADUREZ']].isna().any().any(), 'Missing release keys')
    require(not d.duplicated(KEY).any(), 'Duplicate release')
    t=pd.to_datetime(d.VALUATION_DATE); m=pd.to_datetime(d.FECHA_MADUREZ)
    require(m.eq(t+pd.DateOffset(months=12)+pd.Timedelta(days=90)).all(), 'Invalid maturity')
    require(m.between(lo,hi).all(), 'Release outside simulated interval')
    require(d.estado_resultado.isin(['etiquetada','desconocida']).all(), 'Invalid outcome state')
    known=d.estado_resultado.eq('etiquetada')
    require(d.loc[known,Y].isin([0,1]).all(), 'Invalid label')
    require(d.loc[~known,[Y,F,'FUT_FECHA']].isna().all().all(), 'Future data on unknown outcome')
    f=pd.to_datetime(d.loc[known,'FUT_FECHA'])
    require((f.ge(t[known]+pd.DateOffset(months=12)-pd.Timedelta(days=90)) & f.le(m[known]) & f.gt(t[known])).all(), 'Future date outside window')
    require(np.isfinite(d.loc[known,F]).all() and d.loc[known,F].ge(0).all(), 'Invalid future value')

def compare_original(d, reference, model, source, evidence):
    base=reference/'data/processed'; protocol=json.loads((base/'09_protocolo.json').read_text())
    require(protocol['sha256_dataset']==source['dataset_sha256'], 'Different PSet3 dataset')
    require(digest(base/'09_split_manifest.csv')==protocol['sha256_split'], 'Split hash mismatch')
    split=pd.read_csv(base/'09_split_manifest.csv'); test=split.loc[split.split.eq('test'),KEY].copy()
    require(not test.duplicated(KEY).any(), 'Duplicate original test')
    model_id=model['policy']['model_id']; folder=reference/'outputs/artifacts/final'
    path=folder/f'{model_id}.scores.npz'; meta=json.loads((folder/f'{model_id}.predict.json').read_text())
    require(digest(path)==meta['sha256_scores'], 'Original scores hash mismatch')
    with np.load(path,allow_pickle=False) as z:
        require(np.array_equal(z['player_id'],test.PLAYER_ID.to_numpy()), 'Original ID order mismatch')
        require(np.array_equal(z['date'],pd.to_datetime(test.VALUATION_DATE).astype('datetime64[us]').astype('int64').to_numpy()), 'Original date order mismatch')
        require(str(z['sha256_modelo'])==meta['sha256_modelo'], 'Original model hash mismatch')
        test['original_p']=z['scores'].astype(float)
    known=d[d.estado_resultado.eq('etiquetada')]
    joined=test.merge(known,on=KEY,how='outer',validate='one_to_one',indicator=True)
    require(joined._merge.eq('both').all(), 'Original test keys differ from released labels')
    delta=abs(joined.original_p-joined.probabilidad)
    # NPZ storage can round probabilities; decisions must still agree exactly.
    np.testing.assert_allclose(joined.original_p,joined.probabilidad,rtol=0,atol=1e-7)
    require(((joined.original_p>=model['probability_threshold']).astype(int)==joined.clase_predicha).all(), 'Original classification differs')
    require(((joined.original_p*joined[V]>=model['economic_threshold_eur']).astype(int)==joined.revision_prioritaria).all(), 'Original priority differs')
    require(digest(evidence)==model['policy']['holdout_evidence_sha256'], 'Section 4 evidence hash mismatch')
    old=pd.read_csv(evidence,dtype={'version':str},float_precision='round_trip')
    rows=[]
    for r in metrics(d):
        if r['politica']=='heuristica': continue
        prev=old[(old.version==model['version'])&(old.politica==r['politica'])]
        require(len(prev)==1,'Missing original policy metrics')
        for key in ['n','roc_auc','average_precision','brier','precision','recall','f1','f2','n_alertas','n_alertas_heuristica','perdida_valor_no_alertada_eur','cobertura_monetaria','reduccion_no_alertada']:
            a=float(r[key]); b=float(prev.iloc[0][key]); tol=1e-5 if key.endswith('_eur') else 1e-7
            require(np.isclose(a,b,rtol=0,atol=tol,equal_nan=True), f'Historical metric differs: {r["politica"]}/{key}: {a} != {b}')
            rows.append(dict(politica=r['politica'],metrica=key,simulacion=a,pset4_seccion4=b,diferencia=a-b))
    return pd.DataFrame(rows),dict(n=len(joined),max_abs_probability_difference=float(delta.max()),original_scores_sha256=digest(path),section4_evidence_sha256=digest(evidence))

def main(args):
    source=json.loads(args.source.read_text()); pred=json.loads(args.predictions.read_text()); model=pred['model']
    require(source['schema_version']==pred['schema_version']==1,'Unsupported schema')
    require(source['dataset_sha256']==pred['dataset_sha256'] and digest(args.source)==pred['source_manifest_sha256'],'Source mismatch')
    require(source['escenario']==pred['scenario'] and pred['scenario'] in {'historico','control_aleatorio','deriva_datos','deriva_concepto'},'Scenario mismatch')
    require(not args.reference or pred['scenario']=='historico','Original holdout comparison is only valid for historical replay')
    require(len(source['lotes'])==len(pred['periods']) and len(source['lotes'])>0,'Incomplete campaign')
    received=[]; releases=[]; rows=[]; cohorts=[]; inventory=[]; done=set(); prior=None
    for s,p in zip(source['lotes'],pred['periods']):
        require(all(s[x]==p[x] for x in ['lote','inicio','cierre']), 'Period mismatch')
        lo,hi=pd.Timestamp(s['inicio']),pd.Timestamp(s['cierre'])
        require(lo<=hi and (prior is None or lo==prior+pd.Timedelta(days=1)),'Nonconsecutive periods')
        x=read_csv(args.predictions.parent/p['predicciones'],p['predicciones_sha256'])
        require(len(x)==p['n'] and not x.duplicated(KEY).any() and not x[KEY].isna().any().any(),'Invalid prediction count or keys')
        require(pd.to_datetime(x.VALUATION_DATE).between(lo,hi).all() and x.fecha_simulada.eq(x.VALUATION_DATE).all(),'Prediction dates outside period')
        for c,v in dict(lote=s['lote'],escenario=pred['scenario'],execution_id=pred['execution_id'],estado='ok',model_version=model['version'],run_id=model['run_id'],policy_hash=model['policy_hash'],dataset_sha256=source['dataset_sha256'],input_file_sha256=s['entradas_sha256']).items():
            require(x[c].eq(v).all(),f'Prediction metadata mismatch: {c}')
        require(x.probabilidad.between(0,1).all() and np.isfinite(x[V]).all() and x[V].gt(0).all(),'Invalid prediction values')
        require(x.probability_threshold.eq(model['probability_threshold']).all() and x.economic_threshold_eur.eq(model['economic_threshold_eur']).all(),'Policy mismatch')
        np.testing.assert_allclose(x.score_economico,x.probabilidad*x[V],rtol=1e-12,atol=1e-8)
        require(x.clase_predicha.eq((x.probabilidad>=model['probability_threshold']).astype(int)).all() and x.revision_prioritaria.eq((x.score_economico>=model['economic_threshold_eur']).astype(int)).all() and x.alerta_heuristica.isin([0,1]).all(),'Decision mismatch')
        for col,key in [('clase_predicha','clasificaciones_positivas'),('revision_prioritaria','revisiones'),('alerta_heuristica','revisiones_heuristica')]:
            require(int(x[col].sum())==p[key],f'Summary mismatch: {col}')
        received.append(x); allpred=pd.concat(received,ignore_index=True)
        require(not allpred.duplicated(KEY).any() and allpred.prediction_id.is_unique,'Duplicate prediction')
        y=read_csv(args.source.parent/s['resultados'],s['resultados_sha256']); validate_release(y,lo,hi)
        new=y.merge(allpred,on=KEY,how='left',validate='one_to_one',indicator=True)
        require(new._merge.eq('both').all(),'Outcome without prior prediction'); new=new.drop(columns='_merge')
        known=new.estado_resultado.eq('etiquetada'); require(new.loc[known,Y].eq((100*new.loc[known,F]<=70*new.loc[known,V]).astype(int)).all(),'Target inconsistent with values')
        releases.append(new); cumulative=pd.concat(releases,ignore_index=True)
        require(not cumulative.duplicated(KEY).any(),'Duplicate outcome across periods')
        expected=allpred.loc[(pd.to_datetime(allpred.VALUATION_DATE)+pd.DateOffset(months=12)+pd.Timedelta(days=90)).le(hi),KEY]
        require(len(expected.merge(cumulative[KEY],on=KEY,how='inner'))==len(expected)==len(cumulative),'Mature outcome coverage mismatch')
        for kind,data in [('nuevas',new),('acumuladas',cumulative)]:
            rows.extend(dict(lote_cierre=s['lote'],cierre=s['cierre'],ventana=kind,model_version=model['version'],**r) for r in metrics(data))
        for cohort,frame in allpred.groupby('lote'):
            if cohort in done: continue
            end=next(q['cierre'] for q in source['lotes'] if q['lote']==cohort)
            if pd.Timestamp(end)+pd.DateOffset(months=12)+pd.Timedelta(days=90)<=hi:
                data=cumulative[cumulative.lote.eq(cohort)]; require(len(data)==len(frame),'Incomplete mature cohort')
                cohorts.extend(dict(lote_prediccion=cohort,lote_cierre=s['lote'],cierre=s['cierre'],model_version=model['version'],**r) for r in metrics(data)); done.add(cohort)
        inventory.append(dict(lote=s['lote'],nuevas=len(x),acumuladas=len(allpred),maduras_nuevas=len(new),maduras_acumuladas=len(cumulative),etiquetas_nuevas=int(known.sum()),etiquetas_acumuladas=int(cumulative[Y].notna().sum()),maduras_sin_etiqueta=int(cumulative[Y].isna().sum()),pendientes_madurez=len(allpred)-len(cumulative)))
        prior=hi
    require(len(allpred)==pred['n'],'Campaign count mismatch')
    comparison=None; audit=None
    if args.reference: comparison,audit=compare_original(cumulative,args.reference,model,source,args.evidence)
    args.out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out/'05_desempeno_temporal.csv',index=False)
    pd.DataFrame(cohorts).to_csv(args.out/'05_desempeno_cohortes.csv',index=False)
    pd.DataFrame(inventory).to_csv(args.out/'05_evaluacion_inventario.csv',index=False)
    if comparison is not None:
        comparison.to_csv(args.out/'05_equivalencia_holdout.csv',index=False)
        (args.out/'05_equivalencia_holdout.json').write_text(json.dumps(audit,indent=2)+'\n')
        print('Historical holdout equivalence: OK',audit)
    print(pd.DataFrame(rows).query("ventana == 'acumuladas' and politica == 'priorizacion'") [['lote_cierre','n','positivos','roc_auc','reduccion_no_alertada','n_alertas','n_alertas_heuristica']].to_string(index=False))
    print('No inference, fitting or Registry changes.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('data/simulacion/historico/manifest.json'))
    parser.add_argument('--predictions',type=Path,default=Path('data/simulacion/predicciones_historico/manifest.json'))
    parser.add_argument('--out',type=Path,default=Path('outputs/csvs'))
    parser.add_argument('--reference',type=Path,help='Original PSet3 directory for exact holdout comparison')
    parser.add_argument('--evidence',type=Path,default=Path('outputs/csvs/04_politica_individual_holdout.csv'))
    main(parser.parse_args())
