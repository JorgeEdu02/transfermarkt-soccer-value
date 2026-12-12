"""Etapa 14. Selección reproducible exclusivamente sobre CV de desarrollo."""
import json, gc, os
from pathlib import Path
import numpy as np
import pandas as pd
from src.config import RAIZ, CSVS, FIGS, OBJETIVO
from src.validacion import ANIOS_CV, SEMILLA, PROTOCOLO, sha256, cargar_experimento
from src.pipeline import entradas, FEATURE_SETS
from src.modelos import FAMILIAS, crear_modelo
from src.baselines import regla
from src.metricas import evaluar_scores, evaluar_alertas, alertas_top_k, reduccion_no_alertada, PRESUPUESTOS
from src.metricas_tuning import desempate_canonico
from src.tuning import contrato, guardar, rutas, OUT as TUNING
from src.balanceo import OUT as BALANCEO
from src.tracking import EXPERIMENTO

OUT = RAIZ/'outputs/artifacts/seleccion'
ANT = RAIZ/'outputs/artifacts/candidatos'
REGLA = '14-v1-default-std-best-per-algorithm; eligible-auc-one-std; max-cm-exposure-distinct-algorithms'
MET = ['roc_auc','average_precision','brier','recall','precision','f1','f2','tasa_alertas','fit_s','infer_ms_fila']


def verificar(cond, mensaje):
    if not cond: raise ValueError(mensaje)


def cerca(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8,equal_nan=True)


def seleccionar(tabla):
    """No usa test. La SD es una regla práctica, no una prueba estadística."""
    s=tabla.copy()
    verificar(len(s)==134 and s.id.nunique()==134,'Se requieren 134 candidatos únicos')
    base=(s[s.tratamiento.eq('default')].sort_values(['auc','id'],ascending=[False,True])
          .drop_duplicates('modelo').set_index('modelo'))
    verificar(len(base)==7,'Faltan defaults')
    s['default_auc']=s.modelo.map(base.auc); s['default_sd']=s.modelo.map(base.auc_sd)
    s['delta_default']=s.auc-s.default_auc
    s['mejora_criterio']=s.delta_default.ge(s.default_sd)
    s['admisible']=s.tratamiento.eq('default') | s.mejora_criterio
    # Si hay mejora comprobada en un algoritmo, no se excluye su default: sigue siendo alternativa.
    tecnico=s[s.admisible].sort_values(['auc','auc_sd','id'],ascending=[False,True,True]).iloc[0]
    piso=float(tecnico.auc-tecnico.auc_sd)
    s['competitivo']=s.admisible & s.auc.ge(piso)
    verificar(s.loc[s.competitivo,'cm_exposicion'].notna().all(),'Faltan métricas económicas')
    s['motivo']=np.select([~s.admisible,~s.competitivo],['tuning_no_supera_sd_default','fuera_banda_auc'],default='competitivo')
    s=s.sort_values(['competitivo','cm_exposicion','auc','brier','auc_sd','infer_ms_fila','fit_s','id'],ascending=[False,False,False,True,True,True,True,True]).reset_index(drop=True)
    s['ranking_economico_competitivo']=pd.Series(pd.NA,index=s.index,dtype='Int64')
    s.loc[s.competitivo,'ranking_economico_competitivo']=np.arange(1,int(s.competitivo.sum())+1)
    a=s[s.competitivo].iloc[0]; b=s[s.competitivo & s.modelo.ne(a.modelo)].iloc[0]
    s['finalista']=s.id.map({a.id:'preferido_cv',b.id:'alternativa_cv'}).fillna('no')
    return s, [a.id,b.id], str(tecnico.id), piso


def score_politica(p,v,pol):
    if pol=='probabilidad': return np.asarray(p,dtype=float)
    if pol=='exposicion': return np.asarray(p,dtype=float)*np.asarray(v,dtype=float)
    if pol=='solo_valor': return np.asarray(v,dtype=float)
    raise ValueError(pol)


def alerta_presupuesto(p,v,ref,tie,pol='exposicion'):
    z=score_politica(p,v,pol); k=int(np.sum(ref)); a=alertas_top_k(z,k,tie)
    return a, float(z[a==1].min()) if k else None


def obtener_catalogo(runs):
    # El servidor es fuente de run_id/model_uri; jamás elegir por nombre ambiguo.
    t=pd.read_csv(CSVS/'13_balanceo_tuning_consolidado.csv',dtype={'run_id':str})
    verificar(len(t)==120 and t.run_id.nunique()==120,'Tuning consolidado incompleto')
    plan=json.loads((TUNING/'plan_core.json').read_text())
    pb=json.loads((BALANCEO/'plan_balanceo.json').read_text())
    bmap={(x['modelo'],x['feature_set'],x['config']):x['parametros'] for x in pb}
    registros=[]
    for n in FAMILIAS:
        for fs in FEATURE_SETS:
            r=runs[(runs['tags.fase']=='candidato') & (runs['tags.modelo']==n) & (runs['tags.feature_set']==fs)]
            verificar(len(r)==1,f'Default ausente/duplicado: {n}/{fs}')
            registros.append(dict(id=f'{n}_{fs}_default',modelo=n,feature_set=fs,config=0,tratamiento='default',run_id=r.run_id.item(),parametros={},directorio=ANT))
    for r in t.itertuples():
        n,fs,i,tr=r.modelo,r.feature_set,int(r.config),r.tratamiento
        verificar(tr in ['balanceado','sin_balanceo'],'Tratamiento desconocido')
        pa=bmap[(n,fs,i)] if tr=='balanceado' else plan[n][i-1]
        registros.append(dict(id=f'{n}_{fs}_{i:03d}_{tr}',modelo=n,feature_set=fs,config=i,tratamiento=tr,run_id=r.run_id,parametros=pa,directorio=BALANCEO if tr=='balanceado' else TUNING))
    verificar(len({x['run_id'] for x in registros})==134,'Run IDs duplicados')
    for x in registros:
        r=runs[runs.run_id.eq(x['run_id'])]; verificar(len(r)==1,'Run no encontrado')
        r=r.iloc[0]; verificar(r.status=='FINISHED' and str(r['tags.registro_completo']).lower()=='true' and str(r['tags.holdout_evaluado']).lower()=='false','Run no válido: '+x['id'])
        verificar(r['tags.modelo']==x['modelo'] and r['tags.feature_set']==x['feature_set'] and str(r['tags.artifact_fold']) in ['2021','2021.0'],'Identidad de run incorrecta')
        verificar(r['tags.fase']==('candidato' if x['tratamiento']=='default' else 'tuning'),'Fase incorrecta')
        if x['tratamiento']=='balanceado': verificar(r['tags.tratamiento']=='balanceado','Tag balanceo incorrecto')
        for k,v in x['parametros'].items():
            # MLflow search_runs entrega strings; pandas exportado puede inferir numéricos.
            actual=r.get('params.'+k); verificar(str(actual)==str(v) or (isinstance(v,(float,int)) and not isinstance(v,bool) and float(actual)==v),f'Parámetro {k} no coincide')
        x['model_uri']=r['tags.model_uri']; verificar(isinstance(x['model_uri'],str) and x['model_uri'].startswith('models:/'),'Modelo MLflow no disponible')
        x['auc_mlflow']=float(r['metrics.val_roc_auc_mean']); x['ap_mlflow']=float(r['metrics.val_average_precision_mean']); x['brier_mlflow']=float(r['metrics.val_brier_mean'])
    return registros


def path_fold(x,a):
    return (ANT/f"{x['modelo']}_{x['feature_set']}_{a}.json" if x['tratamiento']=='default' else rutas(x['modelo'],x['feature_set'],x['config'],a,x['directorio']))


def leer_fold(x,a,iv):
    path=path_fold(x,a); r=json.loads(path.read_text()); npz=path.with_suffix('.npz')
    if x['tratamiento']!='default':
        verificar(r['parametros']==x['parametros'] and sha256(npz)==r['sha256_scores'],'Checkpoint tuning inválido')
    with np.load(npz,allow_pickle=False) as z:
        verificar(np.array_equal(z['indices'],iv),'Índices OOF desalineados'); p=z['scores']
    verificar(p.shape==(len(iv),) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Score inválido')
    return r,p,sha256(npz)


def evaluar_politica(y,p,v,f,ref,tie,pol):
    z=score_politica(p,v,pol); rows=[]; omit=evaluar_alertas(y,ref,v,f)['perdida_valor_no_alertada_eur']
    for tag,k in [(f'top_{int(q*100)}',int(np.ceil(q*len(y)))) for q in PRESUPUESTOS]+[('igual_heuristica',int(ref.sum()))]:
        a=alertas_top_k(z,k,tie)
        r=evaluar_alertas(y,a,v,f); rows.append(dict(politica=pol,presupuesto=tag,k=k,**r,reduccion_no_alertada=reduccion_no_alertada(r['perdida_valor_no_alertada_eur'],omit),umbral=float(z[a==1].min()) if a.any() else np.nan))
    return rows


def agregar(catalogo,d,folds):
    y=d[OBJETIVO].astype(int).to_numpy(); v=d.MARKET_VALUE_IN_EUR.to_numpy(); f=d.FUT_VALOR_EUR.to_numpy(); ref=regla(d); tie=desempate_canonico(d)
    rows=[]; pol=[]; audits=[]; summary=[]
    for x in catalogo:
        rr=[]; tr=[]; pp=[]
        for a,(it,iv) in zip(ANIOS_CV,folds):
            verificar(d.FECHA_MADUREZ.iloc[it].max()<d.VALUATION_DATE.iloc[iv].min(),'Purga incorrecta')
            r,p,h=leer_fold(x,a,iv); m=next(z for z in r['metricas'] if z['rol']=='val'); mt=next(z for z in r['metricas'] if z['rol']=='train')
            sc=evaluar_scores(y[iv],p); al=evaluar_alertas(y[iv],p>=.5,v[iv],f[iv]);
            for k,val in {**sc,**al}.items(): cerca(val,m[k])
            rr.append(dict(id=x['id'],fold=a,**{k:m[k] for k in MET})); tr.append(mt['roc_auc'])
            pp.extend(dict(id=x['id'],fold=a,**z) for pol0 in ['probabilidad','exposicion'] for z in evaluar_politica(y[iv],p,v[iv],f[iv],ref[iv],tie[iv],pol0))
            audits.append(dict(id=x['id'],fold=a,sha256_scores=h,n=len(iv),estado='OK'))
        R=pd.DataFrame(rr); P=pd.DataFrame(pp); q=P[P.presupuesto.eq('igual_heuristica')]
        for k in ['auc','ap','brier']: cerca(R[{'auc':'roc_auc','ap':'average_precision','brier':'brier'}[k]].mean(),x[k+'_mlflow'])
        rec={k:x[k] for k in ['id','modelo','feature_set','config','tratamiento','run_id','model_uri']}
        rec.update(auc=R.roc_auc.mean(),auc_sd=R.roc_auc.std(),ap=R.average_precision.mean(),brier=R.brier.mean(),auc_train=np.mean(tr),brecha=np.mean(tr)-R.roc_auc.mean(),fit_s=R.fit_s.mean(),infer_ms_fila=R.infer_ms_fila.mean(),recall_05=R.recall.mean(),precision_05=R.precision.mean())
        for po in ['probabilidad','exposicion']:
            g=q[q.politica.eq(po)]; rec.update({f'cm_{po}':g.cobertura_monetaria.mean(),f'cm_sd_{po}':g.cobertura_monetaria.std(),f'omitida_{po}':g.perdida_valor_no_alertada_eur.sum()})
        summary.append(rec); rows.extend(rr); pol.extend(pp)
    refs=[]
    for a,(it,iv) in zip(ANIOS_CV,folds):
        refs.extend(dict(fold=a,**z) for z in evaluar_politica(y[iv],np.zeros(len(iv)),v[iv],f[iv],ref[iv],tie[iv],'solo_valor'))
        refs.extend(dict(fold=a,**{**z,'politica':'dummy_prior'}) for z in evaluar_politica(y[iv],np.full(len(iv),y[it].mean()),v[iv],f[iv],ref[iv],tie[iv],'probabilidad'))
        k=int(ref[iv].sum()); refs.append(dict(fold=a,politica='heuristica',presupuesto='igual_heuristica',k=k,**evaluar_alertas(y[iv],ref[iv],v[iv],f[iv]),reduccion_no_alertada=0.,umbral=np.nan))
    return tuple(pd.DataFrame(z) for z in [summary,rows,pol,audits,refs])


def diagnostico_finalistas(ids,catalogo,d,folds,hilos,mlflow):
    """Importancia por permutación sobre 2021, sin entrenamiento nuevo ni acceso a test."""
    from sklearn.inspection import permutation_importance
    from threadpoolctl import threadpool_limits
    from sklearn.metrics import roc_auc_score
    it,iv=folds[-1]; rng=np.random.default_rng(SEMILLA); ix=np.sort(rng.choice(iv,size=min(4000,len(iv)),replace=False)); y=d[OBJETIVO].astype(int).to_numpy(); rows=[]; check=[]
    for ident in ids:
        x=next(z for z in catalogo if z['id']==ident); _,p,_=leer_fold(x,ANIOS_CV[-1],iv); old=p[np.searchsorted(iv,ix)]
        X=entradas(d,x['feature_set']).iloc[ix].copy(); m=mlflow.sklearn.load_model(x['model_uri'])
        with threadpool_limits(limits=hilos):
            s=m.predict_proba(X)[:,1]; np.testing.assert_allclose(s,old,rtol=1e-6,atol=1e-7)
            # Scorer callable avoids dependence on classifier tags of third-party estimators.
            def scorer(est,X,y): return roc_auc_score(y,est.predict_proba(X)[:,1])
            imp=permutation_importance(m,X,y[ix],scoring=scorer,n_repeats=3,random_state=SEMILLA,n_jobs=1)
        rows.extend(dict(id=ident,feature=c,auc_drop_mean=float(a),auc_drop_std=float(b),n=len(ix),fold=ANIOS_CV[-1]) for c,a,b in zip(X.columns,imp.importances_mean,imp.importances_std))
        check.append(dict(id=ident,n=len(ix),max_delta=float(np.abs(s-old).max()),auc_muestra=roc_auc_score(y[ix],s),estado='OK'))
        del m; gc.collect()
    return pd.DataFrame(rows),pd.DataFrame(check)


def ejecutar(hilos=4):
    import mlflow, mlflow.sklearn
    OUT.mkdir(parents=True,exist_ok=True); CSVS.mkdir(parents=True,exist_ok=True); FIGS.mkdir(parents=True,exist_ok=True)
    c=json.loads((TUNING/'contrato.json').read_text()); verificar(contrato(hilos)==c,'Contrato tuning no coincide')
    cb=json.loads((BALANCEO/'contrato.json').read_text()); verificar(cb['tuning']==c,'Contrato balanceo no coincide')
    for p,h in cb['codigo_balanceo'].items(): verificar(sha256(RAIZ/p)==h,'Código balanceo modificado')
    for p,h in cb['sha256_fuentes'].items(): verificar(sha256(CSVS/p)==h,'CSV fuente modificado')
    verificar(sha256(TUNING/'plan_core.json')==cb['sha256_plan_core'],'Plan original modificado')
    ca=json.loads((ANT/'contrato.json').read_text()); verificar(ca['protocolo']==c['protocolo'],'Contrato default distinto')
    for p,h in ca['codigo'].items(): verificar(sha256(RAIZ/p)==h,'Código default modificado')
    mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI','http://localhost:5000')); exp=mlflow.get_experiment_by_name(EXPERIMENTO); verificar(exp is not None,'Experimento MLflow no existe')
    runs=mlflow.search_runs(experiment_ids=[exp.experiment_id]); catalogo=obtener_catalogo(runs)
    d,folds=cargar_experimento(); S,F,P,V,B=agregar(catalogo,d,folds); S,ids,tecnico,piso=seleccionar(S)
    # Contrastar política recomputada con informes anteriores, por corrida/fold/presupuesto.
    for filename,trat in [('13_politica_economica_folds.csv','sin_balanceo'),('13_balanceo_politica_folds.csv','balanceado'),('13_politica_default_folds.csv','default')]:
        r=pd.read_csv(CSVS/filename); k=['modelo','feature_set']+([] if trat=='default' else ['config']); a=S[S.tratamiento.eq(trat)][k+['id']]; r=r.merge(a,on=k,validate='many_to_one'); keys=['id','fold','politica','presupuesto']; m=r.merge(P,on=keys,suffixes=('_old','_new'),validate='one_to_one'); verificar(len(m)==len(r),'Política anterior incompleta')
        for field in ['k','cobertura_monetaria','perdida_valor_no_alertada_eur','recall','precision']: cerca(m[field+'_old'],m[field+'_new'])
    print(S[S.finalista.ne('no')][['id','auc','auc_sd','cm_exposicion','brier','fit_s','infer_ms_fila']].to_string(index=False),flush=True)
    for name,df in [('ranking',S),('folds',F),('politicas',P),('auditoria_oof',V),('referencias',B)]: df.to_csv(CSVS/f'14_{name}.csv',index=False)
    cal=[]
    for ident in ids:
        x=next(z for z in catalogo if z['id']==ident)
        for a,(_,iv) in zip(ANIOS_CV,folds):
            _,p,_=leer_fold(x,a,iv); y=d[OBJETIVO].iloc[iv].astype(int).to_numpy()
            bins=np.minimum((p*10).astype(int),9)
            for j in np.unique(bins):
                mask=bins==j; cal.append(dict(id=ident,fold=a,bin=int(j),n=int(mask.sum()),prob_media=float(p[mask].mean()),frecuencia=float(y[mask].mean())))
    pd.DataFrame(cal).to_csv(CSVS/'14_calibracion.csv',index=False)
    paired=F[F.id.eq(ids[0])].merge(F[F.id.eq(ids[1])],on='fold',suffixes=('_preferido','_alternativa'),validate='one_to_one')
    paired['delta_auc']=paired.roc_auc_preferido-paired.roc_auc_alternativa
    paired.to_csv(CSVS/'14_finalistas_cv.csv',index=False)
    I,C=diagnostico_finalistas(ids,catalogo,d,folds,hilos,mlflow); I.to_csv(CSVS/'14_importancia.csv',index=False); C.to_csv(CSVS/'14_reproduccion_modelos.csv',index=False)
    # Freeze only after audit and reproduction; no changes permitted after holdout evaluation.
    policy=dict(tipo='top_k_dinamico',score='p_por_valor_actual',presupuesto='numero_alertas_regla_heuristica_en_lote',desempate='id_fecha_us_seed42_v1',umbral='k_esimo_score_descendente; resolver empates con hash; k=0 sin alertas',coste='maximizar cobertura monetaria bajo capacidad de revisión fija; no se conoce coste unitario FP/FN')
    final=[]
    for role,ident in zip(['preferido_cv','alternativa_cv'],ids):
        x=next(z for z in catalogo if z['id']==ident); r=S[S.id.eq(ident)].iloc[0]
        final.append(dict(rol=role,**{k:x[k] for k in ['id','modelo','feature_set','config','tratamiento','run_id','model_uri','parametros']},auc=float(r.auc),auc_sd=float(r.auc_sd),cm_exposicion=float(r.cm_exposicion),brier=float(r.brier)))
    freeze=dict(version=REGLA,protocolo=c['protocolo'],hilos=hilos,holdout_evaluado=False,mejor_auc_admisible=tecnico,piso_auc=piso,politica=policy,finalistas=final,sha256_ranking=sha256(CSVS/'14_ranking.csv'),sha256_oof=sha256(CSVS/'14_auditoria_oof.csv'),codigo={k:sha256(RAIZ/k) for k in ['src/seleccion_final.py','scripts/14_seleccion_modelo.py']})
    path=OUT/'finalistas.json'
    if path.exists(): verificar(json.loads(path.read_text())==freeze,'Selección congelada distinta; no sobrescribir')
    else: guardar(path,freeze)
    runs.to_csv(RAIZ/'docs/corridas.csv',index=False)
    figuras(S,F,P,B,I,ids)
    print('134 candidatos; 536 folds OOF auditados; 2 finalistas congelados; holdout no evaluado.',flush=True)
    return freeze


def figuras(S,F,P,B,I,ids):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5));
    for tr,g in S.groupby('tratamiento'): ax.scatter(g.auc,g.cm_exposicion,s=20,alpha=.55,label=tr)
    for i in ids:
        r=S[S.id.eq(i)].iloc[0]; ax.annotate(i,(r.auc,r.cm_exposicion),xytext=(4,6),textcoords='offset points',fontsize=8)
    ax.set(xlabel='ROC-AUC medio CV',ylabel='Cobertura monetaria p × V (igual K)'); ax.legend(); fig.tight_layout(); fig.savefig(FIGS/'14_ranking.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));
    for i in ids:
        g=F[F.id.eq(i)]; ax.plot(g.fold,g.roc_auc,marker='o',label=i)
    ax.set(xticks=ANIOS_CV,ylabel='ROC-AUC'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS/'14_finalistas_cv.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); q=P[P.id.isin(ids)&P.presupuesto.eq('igual_heuristica')];
    for (i,pol),g in q.groupby(['id','politica']): ax.plot(g.fold,g.cobertura_monetaria,marker='o',label=f'{i} / {pol}')
    for pol,g in B[B.presupuesto.eq('igual_heuristica') & B.politica.ne('dummy_prior')].groupby('politica'): ax.plot(g.fold,g.cobertura_monetaria,linestyle='--',label=pol)
    ax.set(xticks=ANIOS_CV,ylabel='Cobertura monetaria'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(FIGS/'14_politicas.png',dpi=150); plt.close(fig)
    for j,i in enumerate(ids,1):
        g=I[I.id.eq(i)].nlargest(12,'auc_drop_mean').sort_values('auc_drop_mean'); fig,ax=plt.subplots(figsize=(9,5)); ax.barh(g.feature,g.auc_drop_mean,xerr=g.auc_drop_std); ax.set(xlabel='Caída ROC-AUC por permutación',title=i); fig.tight_layout(); fig.savefig(FIGS/f'14_importancia_{j}.png',dpi=150); plt.close(fig)
