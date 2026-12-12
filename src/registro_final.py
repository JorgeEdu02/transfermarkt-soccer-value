"""Registro de los dos modelos ya entrenados y reproducción confirmatoria sin fit."""
import gc
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.config import RAIZ, CSVS, OBJETIVO
from src.validacion import sha256, cargar_experimento, CLAVES, PROTOCOLO
from src.pipeline import entradas
from src.baselines import regla
from src.metricas import evaluar_scores, evaluar_alertas, alertas_top_k
from src.metricas_tuning import desempate_canonico
from src.tracking import EXPERIMENTO

NOMBRE = 'transfermarkt-depreciacion-modelo'
FINAL = RAIZ/'outputs/artifacts/final'
OUT = RAIZ/'outputs/artifacts/registro'
ALIAS = ('champion','challenger')


def exigir(cond, mensaje):
    if not cond: raise RuntimeError(mensaje)


def leer_json(path):
    return json.loads(path.read_text())


def guardar_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n'); tmp.replace(path)


def contrato_final():
    c=leer_json(FINAL/'contrato.json'); r=leer_json(FINAL/'resultado.json')
    exigir(r['holdout_evaluado'] is True and (r['n_train'],r['n_test'])==(279306,63083),'Evaluación incompleta')
    for k,path in [('contrato_sha256',FINAL/'contrato.json'),('sha256_resumen',CSVS/'15_resumen.csv'),('sha256_politicas',CSVS/'15_politicas.csv')]:
        exigir(sha256(path)==r[k],f'Hash diferente: {path}')
    exigir(sha256(RAIZ/'outputs/artifacts/seleccion/finalistas.json')==c['seleccion_sha256'],'Selección alterada')
    exigir(c['protocolo']==leer_json(PROTOCOLO),'Protocolo alterado')
    for path,h in c['codigo'].items(): exigir(sha256(RAIZ/path)==h,'Código alterado: '+path)
    exigir(c['politica']['tipo']=='top_k_dinamico' and c['politica']['score']=='p_por_valor_actual' and c['politica']['presupuesto']=='numero_alertas_regla_heuristica_en_lote' and c['politica']['desempate']=='id_fecha_us_seed42_v1','Política no reconocida')
    exigir([x['id'] for x in c['finalistas']]==[r['preferido_cv'],r['alternativa_cv']]==[x['id'] for x in r['finalistas']],'Orden CV alterado')
    for a,b in zip(c['finalistas'],r['finalistas']):
        exigir(a['run_id']==b['run_id_origen'],'Linaje incorrecto')
        exigir(leer_json(FINAL/(a['id']+'.fit.json'))['sha256_modelo']==b['sha256_modelo'],'Hash modelo incorrecto')
    return c,r


def conexion():
    import mlflow
    import mlflow.sklearn
    uri=os.getenv('MLFLOW_TRACKING_URI','http://localhost:5000')
    mlflow.set_tracking_uri(uri); mlflow.set_registry_uri(uri)
    return mlflow,mlflow.MlflowClient()


def verificar_run(client,x,summary):
    r=client.get_run(x['run_id']); t=r.data.tags
    exigir(r.info.status=='FINISHED' and t.get('registro_completo')=='true' and t.get('fase')=='final' and t.get('artifact_fold')=='full_train' and t.get('holdout_evaluado')=='true' and t.get('model_uri')==x['model_uri'] and t.get('run_id_origen')==x['run_id_origen'],'Corrida final inválida: '+x['id'])
    for k in ('roc_auc','average_precision','brier','cobertura_monetaria'):
        exigir(np.isclose(r.data.metrics['test_'+k],summary[k],rtol=0,atol=1e-10),'Métrica MLflow diferente: '+k)
    lm=client.get_logged_model(x['model_uri'].removeprefix('models:/'))
    exigir(lm.source_run_id==x['run_id'],'Modelo registrado no corresponde al ajuste final')
    return lm


def seleccionar_lote(modelo,d,feature_set='CORE'):
    """Inferencia de lote: solo características históricas y metadatos de la regla."""
    exigir(not d[CLAVES].isna().any().any() and not d.duplicated(CLAVES).any(),'Claves inválidas')
    v=d.MARKET_VALUE_IN_EUR.to_numpy(float)
    exigir(np.isfinite(v).all() and (v>0).all(),'Valores actuales inválidos')
    p=modelo.predict_proba(entradas(d,feature_set))[:,1]
    exigir(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Probabilidades inválidas')
    s=p*v; k=int(regla(d).sum()); a=alertas_top_k(s,k,desempate_canonico(d))
    res=d[CLAVES].copy(); res['probabilidad']=p; res['score_exposicion']=s; res['alerta']=a
    return res


def reproducir(mlflow,client,uri,x,test,summary,hilos):
    model=mlflow.sklearn.load_model(uri)
    with threadpool_limits(limits=hilos): pred=seleccionar_lote(model,test)
    del model; gc.collect()
    # Referencia original: artefacto de la corrida, no otro entrenamiento.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        name=x['id']+'.scores.npz'
        path=Path(client.download_artifacts(x['run_id'],name,tmp))
        meta=leer_json(FINAL/(x['id']+'.predict.json'))
        exigir(sha256(path)==meta['sha256_scores'],'Hash de scores histórico diferente')
        with np.load(path,allow_pickle=False) as z:
            exigir(np.array_equal(z['player_id'],test.PLAYER_ID.to_numpy()) and np.array_equal(z['date'],pd.to_datetime(test.VALUATION_DATE).astype('datetime64[us]').astype('int64').to_numpy()),'Scores desalineados')
            exigir(str(z['sha256_modelo'])==x['sha256_modelo'],'Linaje scores diferente')
            old=z['scores']; delta=float(np.max(np.abs(pred.probabilidad.to_numpy()-old)))
            exigir(np.allclose(pred.probabilidad,old,rtol=0,atol=1e-12),'Predicciones diferentes')
    y=test[OBJETIVO].astype(int).to_numpy()
    m=evaluar_scores(y,pred.probabilidad)
    a=evaluar_alertas(y,pred.alerta,test.MARKET_VALUE_IN_EUR,test.FUT_VALOR_EUR)
    for k in ('roc_auc','average_precision','brier'):
        exigir(np.isclose(m[k],summary[k],rtol=0,atol=1e-7),'Métrica reproducida diferente: '+k)
    for k in ('cobertura_monetaria','perdida_valor_no_alertada_eur','n_alertas'):
        exigir(np.isclose(a[k],summary[k],rtol=0,atol=1e-10),'Política reproducida diferente: '+k)
    return dict(id=x['id'],uri=uri,delta_max=delta,**m,**a,estado='OK')


def registrar(hilos=4, solo_verificar=False):
    c,r=contrato_final(); exigir(c['hilos']==hilos,'Número de hilos diferente')
    mlflow,client=conexion(); summary=pd.read_csv(CSVS/'15_resumen.csv').set_index('id')
    exp=client.get_experiment_by_name(EXPERIMENTO); exigir(exp is not None,'Experimento ausente')
    runs=mlflow.search_runs(experiment_ids=[exp.experiment_id]); exigir(len(runs)==142 and runs.run_id.is_unique and runs.status.eq('FINISHED').all(),'Inventario esperado de 142 corridas FINISHED no coincide')
    exigir(set(runs.loc[runs['tags.holdout_evaluado'].astype(str).str.lower().eq('true'),'run_id'])=={x['run_id'] for x in r['finalistas']},'Holdout no coincide')
    # No abrir nuevas corridas. Las versiones apuntan a los modelos existentes.
    versions=[]
    for alias,x in zip(ALIAS,r['finalistas']):
        lm=verificar_run(client,x,summary.loc[x['id']])
        candidates=client.search_model_versions(f"name = '{NOMBRE}'")
        found=[v for v in candidates if v.tags.get('final_run_id')==x['run_id']]
        exigir(len(found)<=1,'Versiones duplicadas; revisar manualmente')
        if not found:
            exigir(not solo_verificar,'Versión no registrada: '+alias)
            v=mlflow.register_model(x['model_uri'],NOMBRE,tags={'final_run_id':x['run_id'],'logged_model_uri':x['model_uri'],'finalista_id':x['id'],'rol_cv':x['rol_cv'],'politica':'top_k_p_por_valor_actual','presupuesto':'numero_alertas_regla_heuristica_en_lote','desempate':'id_fecha_us_seed42_v1','contrato_sha256':r['contrato_sha256'],'feature_set':'CORE'})
        else: v=found[0]
        v=client.get_model_version(NOMBRE,v.version)
        exigir(v.status=='READY' and v.tags.get('logged_model_uri')==x['model_uri'] and v.tags.get('contrato_sha256')==r['contrato_sha256'],'Versión inválida')
        exigir(v.run_id in (None,'',x['run_id']) and (v.source==lm.artifact_location or v.source==x['model_uri'] or getattr(v,'model_id',None)==lm.model_id),'Origen de versión inválido')
        versions.append(dict(alias=alias,version=str(v.version),**x))
    exigir(len({v['version'] for v in versions})==2,'Versiones no distintas')
    # Verificar versiones antes de publicar alias. Reproducción no altera selección.
    train,_,test=cargar_experimento(incluir_test=True); exigir(len(train)==r['n_train'] and len(test)==r['n_test'],'Split distinto'); del train; gc.collect()
    out=[]
    for v in versions:
        uri=f"models:/{NOMBRE}/{v['version']}"
        out.append(reproducir(mlflow,client,uri,v,test,summary.loc[v['id']],hilos))
    if not solo_verificar:
        existing=client.get_registered_model(NOMBRE).aliases
        for v in versions: exigir(v['alias'] not in existing or str(existing[v['alias']])==v['version'],'Alias existente apunta a otra versión; no sobrescribir')
        for v in versions: client.set_registered_model_alias(NOMBRE,v['alias'],v['version'])
        client.update_registered_model(NOMBRE,description='Clasificación de depreciación >=30% a 12 meses ±90 días. Champion elegido por CV temporal. La política operativa p×V y top-K está en src/registro_final.py y contrato final; el modelo devuelve probabilidades.')
    for v in versions:
        actual=client.get_model_version_by_alias(NOMBRE,v['alias']); exigir(str(actual.version)==v['version'],'Alias incorrecto')
        # Cargar explícitamente por alias y comprobar métricas, no fit.
        out.append(reproducir(mlflow,client,f"models:/{NOMBRE}@{v['alias']}",v,test,summary.loc[v['id']],hilos))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(versions).to_csv(CSVS/'16_registry.csv',index=False)
    pd.DataFrame(out).to_csv(CSVS/'16_reproduccion.csv',index=False)
    runs.to_csv(RAIZ/'docs/corridas.csv',index=False)
    guardar_json(OUT/'registry.json',dict(nombre=NOMBRE,contrato_sha256=r['contrato_sha256'],politica=c['politica'],versiones=versions,n_corridas=len(runs),sha256_reproduccion=sha256(CSVS/'16_reproduccion.csv')))
    print(pd.DataFrame(out)[['uri','roc_auc','cobertura_monetaria','delta_max','estado']].to_string(index=False))
    print('2 alias verificados, 142 corridas, sin nuevos entrenamientos.')
