"""Etapa 13: selección por AUC, CV temporal congelada, checkpoints atómicos."""
import gc, hashlib, json, platform, time, warnings
import importlib.metadata as md
from pathlib import Path
from contextlib import nullcontext
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.config import RAIZ, CSVS, OBJETIVO
from src.validacion import cargar_experimento, ANIOS_CV, SEMILLA, PROTOCOLO, sha256
from src.pipeline import crear_pipeline, entradas
from src.modelos import crear_modelo,FAMILIAS
from src.baselines import regla
from src.metricas import evaluar_scores,evaluar_alertas,reduccion_no_alertada
from src.metricas_tuning import desempate_canonico,rankings
from src.espacios_busqueda import configuraciones,MODELOS,N_CORE,N_G2
from src.tracking_tuning import agregados

OUT=RAIZ/'outputs/artifacts/tuning'

def guardar(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n'); tmp.replace(path)

def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()

def contrato(hilos):
    paths=['src/modelos.py','src/pipeline.py','src/seleccion.py','src/validacion.py','src/baselines.py','src/metricas.py','src/metricas_tuning.py','src/espacios_busqueda.py','src/tuning.py']
    return dict(protocolo=json.loads(PROTOCOLO.read_text()),versiones={p:md.version(p) for p in ['scikit-learn','xgboost','catboost','numpy','pandas','scipy']},python=platform.python_version(),hilos=hilos,semilla=SEMILLA,desempate='id_fecha_us_seed42_v1',codigo={p:sha256(RAIZ/p) for p in paths},n_core=N_CORE,n_g2=N_G2)

def modelo_config(nombre,params,hilos): return crear_modelo(nombre,hilos).set_params(**params)

def rutas(nombre,fs,i,anio,out=OUT): return out/f'{nombre}_{fs}_{i:03d}_{anio}.json'

def fit_fold(nombre,fs,i,params,anio,it,iv,d,X,hilos,out=OUT):
    path=rutas(nombre,fs,i,anio,out); npz=path.with_suffix('.npz'); modelo_path=path.with_suffix('.joblib')
    if path.exists() and npz.exists():
        r=json.loads(path.read_text()); assert r['parametros']==params
        if sha256(npz)!=r['sha256_scores']: raise ValueError(f'Scores corruptos: {npz}')
        if anio!=ANIOS_CV[-1] or modelo_path.exists(): return r
    assert d.FECHA_MADUREZ.iloc[it].max()<d.VALUATION_DATE.iloc[iv].min()
    y=d[OBJETIVO].astype(int).to_numpy(); v=d.MARKET_VALUE_IN_EUR.to_numpy(); f=d.FUT_VALOR_EUR.to_numpy(); ref=regla(d); tie=desempate_canonico(d)
    m=crear_pipeline(modelo_config(nombre,params,hilos),fs)
    base=dict(modelo=nombre,familia=FAMILIAS[nombre],feature_set=fs,config=i,fold=anio)
    M=[]; K=[]; scores={}
    with warnings.catch_warnings(record=True) as ws, threadpool_limits(limits=hilos):
        warnings.simplefilter('always'); t=time.perf_counter(); m.fit(X.iloc[it],y[it]); fit=time.perf_counter()-t
        for rol,ix in [('train',it),('val',iv)]:
            t=time.perf_counter(); s=m.predict_proba(X.iloc[ix])[:,1]; infer=time.perf_counter()-t
            b=evaluar_alertas(y[ix],ref[ix],v[ix],f[ix]); e=evaluar_alertas(y[ix],s>=.5,v[ix],f[ix])
            M.append(dict(**base,rol=rol,n=len(ix),prevalencia=y[ix].mean(),**evaluar_scores(y[ix],s),**e,reduccion_no_alertada=reduccion_no_alertada(e['perdida_valor_no_alertada_eur'],b['perdida_valor_no_alertada_eur']),fit_s=fit,infer_s=infer,infer_ms_fila=1000*infer/len(ix)))
            K.extend(dict(**base,rol=rol,**r) for r in rankings(y[ix],s,v[ix],f[ix],ref[ix],tie[ix]))
            if rol=='val': scores=dict(indices=iv,scores=s)
    tmp=npz.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**scores); tmp.replace(npz)
    if anio==ANIOS_CV[-1]:
        tmp=modelo_path.with_suffix('.tmp'); joblib.dump(m,tmp,compress=3); tmp.replace(modelo_path)
    r=dict(parametros=params,metricas=M,topk=K,sha256_scores=sha256(npz),avisos=[str(w.message) for w in ws],parametros_efectivos=m.named_steps['modelo'].get_params())
    guardar(path,r); del m; gc.collect(); print(nombre,fs,i,anio,round(M[-1]['roc_auc'],5),round(fit,2),flush=True); return r

def leer_corrida(nombre,fs,i,out=OUT):
    rr=[json.loads(rutas(nombre,fs,i,a,out).read_text()) for a in ANIOS_CV]
    return pd.DataFrame([x for r in rr for x in r['metricas']]),pd.DataFrame([x for r in rr for x in r['topk']])

def ejecutar(modelos=MODELOS,hilos=4,tracking=None,out=OUT):
    out.mkdir(parents=True,exist_ok=True); CSVS.mkdir(parents=True,exist_ok=True)
    c=contrato(hilos); cp=out/'contrato.json'
    if cp.exists() and json.loads(cp.read_text())!=c: raise ValueError('Contrato cambió: archive tuning antes de reiniciar')
    guardar(cp,c); clave=digest(c)[:20]
    plan={n:configuraciones(n) for n in MODELOS}; guardar(out/'plan_core.json',plan)
    d,folds=cargar_experimento()
    def uno(n,fs,i,params):
        X=entradas(d,fs); key=f'13-{clave}-{n}-{fs}-{i:03d}'
        rid=tracking.completa(key) if tracking else None
        ctx=tracking.corrida(key,f'{n}_{fs}_{i:03d}',dict(fase='tuning',familia=FAMILIAS[n],modelo=n,feature_set=fs,artifact_fold='2021'),nested=True) if tracking and not rid else nullcontext()
        with ctx as run_id:
            for a,(it,iv) in zip(ANIOS_CV,folds): fit_fold(n,fs,i,params,a,it,iv,d,X,hilos,out)
            R,K=leer_corrida(n,fs,i,out)
            if tracking and not rid:
                efectivos=json.loads(rutas(n,fs,i,ANIOS_CV[-1],out).read_text())['parametros_efectivos']
                tracking.parametros(dict(**efectivos,semilla=SEMILLA,feature_set=fs,config=i,hilos=hilos,contrato=clave))
                tracking.metricas(agregados(R,K)); tracking.tabla(R,'folds.csv'); tracking.tabla(K,'topk.csv')
                tracking.artefactos([cp,out/'plan_core.json']+[rutas(n,fs,i,a,out).with_suffix(ext) for a in ANIOS_CV for ext in ['.json','.npz']])
                m=joblib.load(rutas(n,fs,i,ANIOS_CV[-1],out).with_suffix('.joblib')); tracking.modelo(m,X.iloc[folds[-1][0]]); tracking.fin(); del m
                guardar(out/f'{n}_{fs}_{i:03d}_tracking.json',{'run_id':run_id})
            elif rid: guardar(out/f'{n}_{fs}_{i:03d}_tracking.json',{'run_id':rid})
        return R[R.rol=='val'].roc_auc.mean()
    for n in modelos:
        parentkey=f'13-{clave}-{n}'
        ctx=tracking.corrida(parentkey,f'tuning_{n}',dict(fase='tuning',familia=FAMILIAS[n],modelo=n,tipo='padre')) if tracking else nullcontext()
        with ctx:
            if tracking: tracking.parametros(dict(semilla=SEMILLA,n_core=N_CORE,n_g2=N_G2,estrategia='random',contrato=clave))
            auc=[(i,uno(n,'CORE',i,p)) for i,p in enumerate(plan[n],1)]
            top=sorted(auc,key=lambda x:(-x[1],x[0]))[:N_G2]; guardar(out/f'{n}_seleccion_g2.json',[i for i,_ in top])
            for i,_ in top: uno(n,'CORE_G2',i,plan[n][i-1])
            if tracking: tracking.metricas({'best_core_auc':max(v for _,v in auc)}); tracking.fin()
        if tracking: tracking.exportar()
