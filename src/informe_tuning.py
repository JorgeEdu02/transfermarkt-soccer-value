"""Resumen, auditoría OOF y política económica separada. No carga holdout."""
import json
import numpy as np
import pandas as pd
from src.config import RAIZ,CSVS,OBJETIVO
from src.validacion import cargar_experimento,ANIOS_CV,PROTOCOLO,sha256
from src.baselines import regla,HeuristicaNegocio,COLUMNAS_REGLA
from src.metricas import evaluar_scores,evaluar_alertas
from src.metricas_tuning import desempate_canonico,rankings
from src.tuning import OUT,rutas,leer_corrida
from src.espacios_busqueda import MODELOS,N_CORE,N_G2
from src.tracking_tuning import agregados

ANT=RAIZ/'outputs/artifacts/candidatos'

def datos():
    d,folds=cargar_experimento(); return d,folds,d[OBJETIVO].astype(int).to_numpy(),d.MARKET_VALUE_IN_EUR.to_numpy(),d.FUT_VALOR_EUR.to_numpy(),regla(d),desempate_canonico(d)

def eq(actual,esperado):
    for k,v in actual.items(): np.testing.assert_allclose(v,esperado[k],rtol=1e-7,atol=1e-8,equal_nan=True,err_msg=k)

def referencia(d,folds,y,v,f,ref,tie):
    c=json.loads((ANT/'contrato.json').read_text()); assert c['protocolo']==json.loads(PROTOCOLO.read_text())
    rows=[]; audit=[]; tech=[]; pol_default=[]
    oldbase=pd.read_csv(CSVS/'10_baselines_topk.csv'); oldbase=oldbase[oldbase.rol.eq('val')].copy(); oldbase['fold']=oldbase.fold.astype(int)
    for a,(it,iv) in zip(ANIOS_CV,folds):
        h=HeuristicaNegocio().fit(d[COLUMNAS_REGLA].iloc[it],y[it]); hs=h.predict_proba(d[COLUMNAS_REGLA].iloc[iv])[:,1]
        for nombre,s in [('heuristica',hs),('dummy',np.full(len(iv),y[it].mean()))]:
            for r in rankings(y[iv],s,v[iv],f[iv],ref[iv],tie[iv],regla_literal=nombre=='heuristica'):
                rows.append(dict(modelo=nombre,feature_set='BASE',fold=a,**r))
                prev=oldbase[(oldbase.modelo==nombre)&(oldbase.fold==a)&(oldbase.presupuesto==r['presupuesto'])].iloc[0]
                audit.append(dict(modelo=nombre,feature_set='BASE',fold=a,presupuesto=r['presupuesto'],cm_anterior=prev.cobertura_monetaria,cm_canonica=r['cobertura_monetaria'],delta=r['cobertura_monetaria']-prev.cobertura_monetaria))
        for p in sorted(ANT.glob(f'*_{a}.json')):
            r=json.loads(p.read_text()); old=next(x for x in r['metricas'] if x['rol']=='val'); n,fs=old['modelo'],old['feature_set']
            with np.load(p.with_suffix('.npz')) as z:
                assert np.array_equal(z['indices'],iv); s=z['scores']
            eq(evaluar_scores(y[iv],s),old); tech.append(old)
            for k in rankings(y[iv],s,v[iv],f[iv],ref[iv],tie[iv]):
                rows.append(dict(modelo=n,feature_set=fs,fold=a,**k)); prev=next(x for x in r['topk'] if x['rol']=='val' and x['presupuesto']==k['presupuesto'])
                audit.append(dict(modelo=n,feature_set=fs,fold=a,presupuesto=k['presupuesto'],cm_anterior=prev['cobertura_monetaria'],cm_canonica=k['cobertura_monetaria'],delta=k['cobertura_monetaria']-prev['cobertura_monetaria']))
                if n in MODELOS: pol_default.append(dict(modelo=n,feature_set=fs,fold=a,politica='probabilidad',**k))
            if n in MODELOS: pol_default.extend(dict(modelo=n,feature_set=fs,fold=a,politica='exposicion',**r) for r in rankings(y[iv],s,v[iv],f[iv],ref[iv],tie[iv],politica='exposicion'))
    T=pd.DataFrame(tech); assert len(T)==56 and not T.duplicated(['modelo','feature_set','fold']).any(), 'Requiere etapa 11 completa (56 checkpoints)'
    A=pd.DataFrame(audit); A.to_csv(CSVS/'13_auditoria_desempate.csv',index=False)
    R=pd.DataFrame(rows); R.to_csv(CSVS/'13_referencias_topk.csv',index=False)
    pd.DataFrame(pol_default).to_csv(CSVS/'13_politica_default_folds.csv',index=False)
    return T,R

def generar(exigir_completo=True):
    d,folds,y,v,f,ref,tie=datos(); T,B=referencia(d,folds,y,v,f,ref,tie)
    c=json.loads((OUT/'contrato.json').read_text()); assert c['protocolo']==json.loads(PROTOCOLO.read_text())
    plan=json.loads((OUT/'plan_core.json').read_text()); M=[]; K=[]; S=[]; P=[]; V=[]; C=[]; estados=[]
    for nombre in MODELOS:
        for fs in ['CORE','CORE_G2']:
            ids=list(range(1,N_CORE+1)) if fs=='CORE' else json.loads((OUT/f'{nombre}_seleccion_g2.json').read_text()) if (OUT/f'{nombre}_seleccion_g2.json').exists() else []
            for i in ids:
                paths=[rutas(nombre,fs,i,a) for a in ANIOS_CV]; n=sum(p.exists() and p.with_suffix('.npz').exists() for p in paths)
                track=OUT/f'{nombre}_{fs}_{i:03d}_tracking.json'; rid=json.loads(track.read_text())['run_id'] if track.exists() else None
                estados.append(dict(modelo=nombre,feature_set=fs,config=i,n_folds=n,run_id=rid))
                if n!=4: continue
                R,Q=leer_corrida(nombre,fs,i); M.append(R); K.append(Q); C.append(dict(modelo=nombre,feature_set=fs,config=i,**plan[nombre][i-1])); base=dict(modelo=nombre,feature_set=fs,config=i)
                S.append(dict(**base,**agregados(R,Q)))
                for a,(it,iv),p in zip(ANIOS_CV,folds,paths):
                    rr=json.loads(p.read_text()); assert rr['parametros']==plan[nombre][i-1]; assert sha256(p.with_suffix('.npz'))==rr['sha256_scores']
                    with np.load(p.with_suffix('.npz')) as z: assert np.array_equal(z['indices'],iv); s=z['scores']
                    assert np.isfinite(s).all() and ((s>=0)&(s<=1)).all() and d.FECHA_MADUREZ.iloc[it].max()<d.VALUATION_DATE.iloc[iv].min()
                    row=next(x for x in rr['metricas'] if x['rol']=='val'); eq(evaluar_scores(y[iv],s),row); eq(evaluar_alertas(y[iv],s>=.5,v[iv],f[iv]),row)
                    for r in rankings(y[iv],s,v[iv],f[iv],ref[iv],tie[iv]):
                        eq({k:v for k,v in r.items() if k!='presupuesto'},next(x for x in rr['topk'] if x['rol']=='val' and x['presupuesto']==r['presupuesto']))
                        P.append(dict(**base,fold=a,politica='probabilidad',**r))
                    P.extend(dict(**base,fold=a,politica='exposicion',**r) for r in rankings(y[iv],s,v[iv],f[iv],ref[iv],tie[iv],politica='exposicion'))
                    V.append(dict(**base,fold=a,n_val=len(iv),estado='OK'))
    E=pd.DataFrame(estados); E.to_csv(CSVS/'13_estado.csv',index=False)
    if not S: raise RuntimeError('No hay configuraciones completas')
    for name,df in [('configuraciones',pd.DataFrame(C)),('tuning_folds',pd.concat(M)),('tuning_topk',pd.concat(K)),('verificacion_oof',pd.DataFrame(V))]: df.to_csv(CSVS/f'13_{name}.csv',index=False)
    S=pd.DataFrame(S).sort_values('val_roc_auc_mean',ascending=False); S.to_csv(CSVS/'13_tuning_resumen.csv',index=False)
    D=T.groupby(['modelo','feature_set']).roc_auc.agg(['mean','std']); Dbest=D.groupby('modelo')['mean'].idxmax(); comp=[]
    for _,r in S.iterrows():
        a=D.loc[(r.modelo,r.feature_set)]; b=D.loc[Dbest[r.modelo]]; delta=r.val_roc_auc_mean-a['mean']; delta_best=r.val_roc_auc_mean-b['mean']; comp.append(dict(modelo=r.modelo,feature_set=r.feature_set,config=r.config,auc=r.val_roc_auc_mean,default_auc=a['mean'],default_std=a['std'],delta=delta,mejora=bool(delta>=a['std']),mejor_default_fs=Dbest[r.modelo][1],mejor_default_auc=b['mean'],mejor_default_std=b['std'],delta_mejor_default=delta_best,mejora_mejor_default=bool(delta_best>=b['std'])))
    pd.DataFrame(comp).to_csv(CSVS/'13_mejora_vs_default.csv',index=False)
    F=pd.concat(M); F=F[F.rol=='val'][['modelo','feature_set','config','fold','roc_auc']]
    F=F.merge(T[['modelo','feature_set','fold','roc_auc']].rename(columns={'roc_auc':'default_auc'}),on=['modelo','feature_set','fold'],validate='many_to_one'); F['delta_auc']=F.roc_auc-F.default_auc; F.to_csv(CSVS/'13_mejora_folds.csv',index=False)
    G=F.pivot(index=['modelo','config','fold'],columns='feature_set',values='roc_auc')
    if 'CORE_G2' in G:
        G=G.dropna().copy(); G['delta_auc']=G.CORE_G2-G.CORE; G.to_csv(CSVS/'13_comparacion_g2_folds.csv')
    g=S.pivot(index=['modelo','config'],columns='feature_set',values='val_roc_auc_mean');
    if 'CORE_G2' in g:
        g=g.dropna().copy(); g['delta_auc']=g.CORE_G2-g.CORE; g.to_csv(CSVS/'13_comparacion_g2.csv')
    pol=pd.DataFrame(P); pol.to_csv(CSVS/'13_politica_economica_folds.csv',index=False)
    keys=['modelo','feature_set','config','politica','presupuesto']; econ=pol.groupby(keys).agg(cm_mean=('cobertura_monetaria','mean'),cm_std=('cobertura_monetaria','std'),precision_mean=('precision','mean'),recall_mean=('recall','mean'),omitida_total=('perdida_valor_no_alertada_eur','sum'),reduccion_mean=('reduccion_no_alertada','mean')).reset_index()
    econ.to_csv(CSVS/'13_politica_economica_resumen.csv',index=False)
    print(S[['modelo','feature_set','config','val_roc_auc_mean','val_roc_auc_std','val_igual_heuristica_cobertura_monetaria_mean']].head(15).to_string(index=False)); print(f'{len(V)}/420 folds; {len(S)}/105 configuraciones; tracking {E.run_id.notna().sum()}/105')
    if exigir_completo:
        if len(S)!=105 or len(V)!=420: raise RuntimeError('Tuning incompleto; resultados parciales conservados')
        for n in MODELOS:
            top=S[(S.modelo==n)&(S.feature_set=='CORE')].sort_values(['val_roc_auc_mean','config'],ascending=[False,True]).head(N_G2).config.tolist()
            assert top==json.loads((OUT/f'{n}_seleccion_g2.json').read_text())
            assert set(top)==set(S[(S.modelo==n)&(S.feature_set=='CORE_G2')].config)
    return S
