"""Etapa 15: ajuste final congelado, evaluación única y registro recuperable."""
import gc
import json
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from threadpoolctl import threadpool_limits
from src.config import RAIZ, CSVS, FIGS, OBJETIVO
from src.validacion import cargar_experimento, PROTOCOLO, SEMILLA, sha256, CLAVES, CORTE
from src.pipeline import entradas, crear_pipeline
from src.modelos import crear_modelo, FAMILIAS
from src.baselines import regla, HeuristicaNegocio
from src.metricas import evaluar_scores, evaluar_alertas, alertas_top_k, reduccion_no_alertada, PRESUPUESTOS
from src.metricas_tuning import desempate_canonico
from src.tuning import contrato, guardar, digest
from src.seleccion_final import score_politica, verificar, cerca
from src.tracking_tuning import Tracking

OUT=RAIZ/'outputs/artifacts/final'
FREEZE=RAIZ/'outputs/artifacts/seleccion/finalistas.json'
TUNING=RAIZ/'outputs/artifacts/tuning/contrato.json'


def leer_plan(hilos):
    s=json.loads(FREEZE.read_text())
    verificar(s['holdout_evaluado'] is False and s['hilos']==hilos,'Selección/recursos no coinciden')
    verificar(s['protocolo']==json.loads(PROTOCOLO.read_text()),'Protocolo diferente')
    verificar(contrato(hilos)==json.loads(TUNING.read_text()),'Contrato tuning diferente')
    for k,h in s['codigo'].items(): verificar(sha256(RAIZ/k)==h,'Código de selección diferente: '+k)
    for k,n in [('sha256_ranking','14_ranking.csv'),('sha256_oof','14_auditoria_oof.csv')]:
        verificar(sha256(CSVS/n)==s[k],'Resultado selección alterado: '+n)
    verificar(len(s['finalistas'])==2 and len({x['modelo'] for x in s['finalistas']})==2,'Finalistas inválidos')
    verificar([x['rol'] for x in s['finalistas']]==['preferido_cv','alternativa_cv'],'Orden inválido')
    p=s['politica']; verificar(p['tipo']=='top_k_dinamico' and p['score']=='p_por_valor_actual' and p['desempate']=='id_fecha_us_seed42_v1' and p['presupuesto']=='numero_alertas_regla_heuristica_en_lote','Política diferente')
    c=dict(seleccion_sha256=sha256(FREEZE),protocolo=s['protocolo'],hilos=hilos,semilla=SEMILLA,politica=p,
        decision='orden_cv_congelado; holdout evaluacion confirmatoria; no reoptimizar',
        codigo={k:sha256(RAIZ/k) for k in ['src/evaluacion_final.py','scripts/15_evaluacion_final.py','src/tracking_tuning.py']},
        finalistas=s['finalistas'])
    path=OUT/'contrato.json'
    if path.exists(): verificar(json.loads(path.read_text())==c,'Contrato final diferente; no sobrescribir')
    else: guardar(path,c)
    return c


def verificar_origen(tr,c):
    for x in c['finalistas']:
        r=tr.m.MlflowClient().get_run(x['run_id'])
        verificar(r.info.status=='FINISHED' and r.data.tags.get('registro_completo')=='true' and r.data.tags.get('model_uri')==x['model_uri'] and r.data.tags.get('holdout_evaluado')=='false','Run origen inválido')
        cerca(r.data.metrics['val_roc_auc_mean'],x['auc'])


def ajustar(x,d,hilos):
    stem=OUT/x['id']; path=stem.with_suffix('.joblib'); meta=stem.with_suffix('.fit.json')
    if meta.exists():
        r=json.loads(meta.read_text()); verificar(path.exists() and sha256(path)==r['sha256_modelo'] and r['n_train']==len(d),'Checkpoint fit inválido'); return r
    X=entradas(d,x['feature_set']); y=d[OBJETIVO].astype(int).to_numpy()
    m=crear_pipeline(crear_modelo(x['modelo'],hilos).set_params(**x['parametros']),x['feature_set'])
    with warnings.catch_warnings(record=True) as ws, threadpool_limits(limits=hilos):
        warnings.simplefilter('always'); t=time.perf_counter(); m.fit(X,y); elapsed=time.perf_counter()-t
        t=time.perf_counter(); p=m.predict_proba(X)[:,1]; infer=time.perf_counter()-t
    tmp=path.with_suffix('.tmp'); joblib.dump(m,tmp,compress=3); tmp.replace(path)
    r=dict(id=x['id'],n_train=len(d),fit_s=elapsed,train_infer_s=infer,train_metricas=evaluar_scores(y,p),parametros_efectivos=m.named_steps['modelo'].get_params(),sha256_modelo=sha256(path),avisos=[str(w.message) for w in ws])
    guardar(meta,r); del m,X,p; gc.collect(); print('FIT',x['id'],elapsed,flush=True); return r


def predecir(x,test,hilos,fit):
    stem=OUT/x['id']; path=stem.with_suffix('.scores.npz'); meta=stem.with_suffix('.predict.json')
    # Se guarda la predicción antes de calcular métricas. Reanudar no repite inferencia.
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            verificar(np.array_equal(z['player_id'],test.PLAYER_ID.to_numpy()) and np.array_equal(z['date'],pd.to_datetime(test.VALUATION_DATE).astype('datetime64[us]').astype('int64').to_numpy()),'Holdout desalineado')
            p=z['scores']; elapsed=float(z['infer_s']); verificar(str(z['sha256_modelo'])==fit['sha256_modelo'],'Modelo scores diferente')
    else:
        m=joblib.load(stem.with_suffix('.joblib')); X=entradas(test,x['feature_set'])
        with threadpool_limits(limits=hilos):
            t=time.perf_counter(); p=m.predict_proba(X)[:,1]; elapsed=time.perf_counter()-t
        tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,player_id=test.PLAYER_ID.to_numpy(),date=pd.to_datetime(test.VALUATION_DATE).astype('datetime64[us]').astype('int64').to_numpy(),scores=p,infer_s=elapsed,sha256_modelo=fit['sha256_modelo']); tmp.replace(path)
        del m,X; gc.collect()
    verificar(p.shape==(len(test),) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Scores inválidos')
    r=dict(sha256_scores=sha256(path),infer_s=elapsed,n=len(test),sha256_modelo=fit['sha256_modelo'])
    if meta.exists(): verificar(json.loads(meta.read_text())==r,'Checkpoint predicción inválido')
    else: guardar(meta,r)
    return p,elapsed


def fila_alertas(id,pol,budget,k,y,a,v,f,ref,umbral):
    r=evaluar_alertas(y,a,v,f); base=evaluar_alertas(y,ref,v,f)['perdida_valor_no_alertada_eur']
    tn,fp,fn,tp=confusion_matrix(y,a,labels=[0,1]).ravel()
    return dict(id=id,politica=pol,presupuesto=budget,k=k,umbral=umbral,**r,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),reduccion_no_alertada_vs_heuristica=reduccion_no_alertada(r['perdida_valor_no_alertada_eur'],base) if k==int(ref.sum()) else np.nan)


def filas_politicas(id,p,y,v,f,ref,tie,politicas):
    rows=[]
    for pol in politicas:
        z=score_politica(p,v,pol)
        for budget,k in [(f'top_{int(q*100)}',int(np.ceil(q*len(y)))) for q in PRESUPUESTOS]+[('igual_heuristica',int(ref.sum()))]:
            a=alertas_top_k(z,k,tie)
            rows.append(fila_alertas(id,pol,budget,k,y,a,v,f,ref,float(z[a==1].min()) if k else np.nan))
    return rows


def calibracion(id,y,p):
    b=np.minimum((p*10).astype(int),9)
    return [dict(id=id,bin=i,n=int((b==i).sum()),prob_media=float(p[b==i].mean()),frecuencia=float(y[b==i].mean())) for i in range(10) if (b==i).any()]


def metricas_final(c,d,test,fits,hilos):
    y=test[OBJETIVO].astype(int).to_numpy(); v=test.MARKET_VALUE_IN_EUR.to_numpy(); f=test.FUT_VALOR_EUR.to_numpy(); ref=regla(test); tie=desempate_canonico(test)
    rows=[]; policies=[]; cal=[]; scores={}
    for x,fit in zip(c['finalistas'],fits):
        id=x['id']; p,elapsed=predecir(x,test,hilos,fit); scores[id]=p
        rows.append(dict(id=id,rol=x['rol'],modelo=x['modelo'],feature_set=x['feature_set'],n_train=len(d),n_test=len(y),prevalencia=y.mean(),auc_cv=x['auc'],auc_sd_cv=x['auc_sd'],cm_cv=x['cm_exposicion'],**evaluar_scores(y,p),train_roc_auc=fit['train_metricas']['roc_auc'],train_average_precision=fit['train_metricas']['average_precision'],train_brier=fit['train_metricas']['brier'],fit_s=fit['fit_s'],infer_s=elapsed,infer_ms_fila=1000*elapsed/len(y)))
        policies.extend(filas_politicas(id,p,y,v,f,ref,tie,['probabilidad','exposicion']))
        policies.append(fila_alertas(id,'probabilidad','umbral_05',int((p>=.5).sum()),y,p>=.5,v,f,ref,.5)); cal.extend(calibracion(id,y,p))
    prior=float(d[OBJETIVO].mean()); dummy=np.full(len(y),prior); heur=HeuristicaNegocio().fit(d,d[OBJETIVO].astype(int)).predict_proba(test)[:,1]
    references=[]
    for id,p in [('dummy_prior',dummy),('heuristica',heur)]:
        references.append(dict(id=id,**evaluar_scores(y,p))); scores[id]=p; cal.extend(calibracion(id,y,p))
        policies.extend(filas_politicas(id,p,y,v,f,ref,tie,['probabilidad']))
    policies.append(fila_alertas('heuristica','regla_literal','igual_heuristica',int(ref.sum()),y,ref,v,f,ref,np.nan))
    policies.extend(filas_politicas('solo_valor',dummy,y,v,f,ref,tie,['solo_valor']))
    S=pd.DataFrame(rows); P=pd.DataFrame(policies); C=pd.DataFrame(cal); B=pd.DataFrame(references)
    q=P[P.id.isin(S.id)&P.politica.eq('exposicion')&P.presupuesto.eq('igual_heuristica')].set_index('id')
    solo=P[(P.id=='solo_valor')&(P.presupuesto=='igual_heuristica')].iloc[0]
    S['brecha_train_test']=S.train_roc_auc-S.roc_auc
    for col in ['recall','precision','f1','f2','tasa_alertas','n_alertas','umbral','cobertura_monetaria','perdida_valor_no_alertada_eur','reduccion_no_alertada_vs_heuristica','tn','fp','fn','tp']:
        S[col]=S.id.map(q[col])
    S['delta_cm_solo_valor']=S.cobertura_monetaria-solo.cobertura_monetaria
    S['depreciacion_objetivo_eur']=float((np.maximum(0,v-f)*(y==1)).sum())
    return S,P,C,B,scores,y


def figuras(S,P,C,scores,y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for tipo in ['roc','pr']:
        fig,ax=plt.subplots(figsize=(8,5))
        for id,p in scores.items():
            if tipo=='roc': a,b,_=roc_curve(y,p); ax.plot(a,b,label=id)
            else: a,b,_=precision_recall_curve(y,p); ax.plot(b,a,label=id)
        if tipo=='roc': ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='FPR',ylabel='TPR')
        else: ax.axhline(y.mean(),ls='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision')
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS/f'15_{tipo}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5)); ax.plot([0,1],[0,1],'--',color='gray')
    for id,g in C.groupby('id'): ax.plot(g.prob_media,g.frecuencia,marker='o',label=id)
    ax.set(xlabel='Probabilidad media',ylabel='Frecuencia observada',xlim=(0,1),ylim=(0,1)); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS/'15_calibracion.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); q=P[P.presupuesto.str.startswith('top_') & ((P.id.isin(S.id)&P.politica.eq('exposicion'))|P.id.eq('solo_valor')|((P.id=='heuristica')&P.politica.eq('probabilidad')))]
    for id,g in q.groupby('id'): ax.plot(g.k/len(y)*100,g.cobertura_monetaria,marker='o',label=id)
    ax.set(xlabel='Porcentaje de alertas',ylabel='Cobertura monetaria'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGS/'15_cobertura.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar(S.modelo,S.fit_s); ax.set(ylabel='Segundos de ajuste final'); fig.tight_layout(); fig.savefig(FIGS/'15_tiempo.png',dpi=150); plt.close(fig)


def registrar(tr,c,x,fit,S,P,C,d):
    id=x['id']; key='15-'+digest(c)[:20]+'-'+id
    rid=tr.completa(key)
    if not rid:
        with tr.corrida(key,'final_'+id,dict(fase='final',modelo=x['modelo'],familia=FAMILIAS[x['modelo']],feature_set=x['feature_set'],rol_cv=x['rol'],run_id_origen=x['run_id'],holdout_evaluado='true',artifact_fold='full_train',politica='top_k_exposicion')) as rid:
            tr.parametros(dict(**fit['parametros_efectivos'],feature_set=x['feature_set'],hilos=c['hilos'],semilla=SEMILLA,politica='p_por_valor_actual',presupuesto='igual_heuristica',contrato=digest(c)))
            r=S[S.id.eq(id)].iloc[0]; tr.metricas({(k if k.startswith('train_') or k.endswith('_cv') or k in ['fit_s','infer_s','infer_ms_fila','n_train','n_test','brecha_train_test'] else 'test_'+k):v for k,v in r.items() if k not in ['id','rol','modelo','feature_set']})
            tr.tabla(S[S.id.eq(id)],'evaluacion_final.csv'); tr.tabla(P[P.id.eq(id)],'politicas.csv'); tr.tabla(C[C.id.eq(id)],'calibracion.csv')
            tr.artefactos([FREEZE,OUT/'contrato.json',OUT/(id+'.fit.json'),OUT/(id+'.predict.json'),OUT/(id+'.scores.npz')])
            m=joblib.load(OUT/(id+'.joblib')); tr.modelo(m,entradas(d,x['feature_set'])); tr.fin(); del m; gc.collect()
    r=tr.m.MlflowClient().get_run(rid); verificar(r.info.status=='FINISHED' and r.data.tags.get('holdout_evaluado')=='true' and r.data.tags.get('registro_completo')=='true','Registro final incompleto')
    cerca(r.data.metrics['test_roc_auc'],S[S.id.eq(id)].roc_auc.item()); cerca(r.data.metrics['test_cobertura_monetaria'],S[S.id.eq(id)].cobertura_monetaria.item())
    return dict(id=id,rol_cv=x['rol'],run_id=rid,model_uri=r.data.tags['model_uri'],run_id_origen=x['run_id'],sha256_modelo=fit['sha256_modelo'])


def ejecutar(hilos=4,solo_plan=False):
    OUT.mkdir(parents=True,exist_ok=True); CSVS.mkdir(parents=True,exist_ok=True); FIGS.mkdir(parents=True,exist_ok=True)
    c=leer_plan(hilos); tr=Tracking(); verificar_origen(tr,c)
    if solo_plan: print(json.dumps(c,indent=2)); return
    # Un proceso exclusivo: el script CLI toma flock. No leer test antes de completar ambos ajustes.
    d,_=cargar_experimento(); verificar(len(d)==279306 and d.FECHA_MADUREZ.max()<CORTE,'Train inesperado')
    fits=[ajustar(x,d,hilos) for x in c['finalistas']]
    del d; gc.collect()
    d,_,test=cargar_experimento(incluir_test=True)
    verificar(len(test)==63083 and test.VALUATION_DATE.min()>=CORTE and test.ESTADO_ETIQUETA.eq('etiquetada').all(),'Test inesperado')
    S,P,C,B,scores,y=metricas_final(c,d,test,fits,hilos)
    for name,frame in [('resumen',S),('politicas',P),('calibracion',C),('referencias',B)]: frame.to_csv(CSVS/f'15_{name}.csv',index=False)
    figuras(S,P,C,scores,y)
    runs=[registrar(tr,c,x,fit,S,P,C,d) for x,fit in zip(c['finalistas'],fits)]
    R=pd.DataFrame(runs); R.to_csv(CSVS/'15_corridas.csv',index=False); tr.exportar()
    resultado=dict(contrato_sha256=sha256(OUT/'contrato.json'),holdout_evaluado=True,n_train=len(d),n_test=len(test),finalistas=runs,sha256_resumen=sha256(CSVS/'15_resumen.csv'),sha256_politicas=sha256(CSVS/'15_politicas.csv'),preferido_cv=runs[0]['id'],alternativa_cv=runs[1]['id'])
    guardar(OUT/'resultado.json',resultado)
    print(S[['id','roc_auc','average_precision','brier','cobertura_monetaria','recall','precision','n_alertas','fit_s','infer_ms_fila']].to_string(index=False)); print('2 modelos finales registrados; holdout evaluado; sin tuning adicional.',flush=True)
