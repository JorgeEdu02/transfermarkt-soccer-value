"""Extensión de etapa 13: comparación pareada de ponderación, sin tocar tuning."""
import gc
import json
import numpy as np
import pandas as pd
import joblib
from src.config import RAIZ, CSVS, OBJETIVO
from src.validacion import ANIOS_CV, SEMILLA, sha256, cargar_experimento
from src.pipeline import entradas
from src.modelos import FAMILIAS
from src.tuning import (OUT as TUNING, contrato, digest, guardar, rutas,
                        fit_fold, leer_corrida)
from src.espacios_busqueda import MODELOS, N_CORE, N_G2
from src.tracking_tuning import agregados
from src.informe_tuning import eq
from src.metricas import evaluar_scores, evaluar_alertas
from src.metricas_tuning import desempate_canonico, rankings
from src.baselines import regla

OUT = RAIZ / 'outputs/artifacts/balanceo'
FS = 'CORE'
TRATAMIENTO = 'balanceado'
KEY = ['modelo', 'feature_set', 'config']


def ponderar(nombre, params):
    if nombre not in MODELOS:
        raise ValueError(nombre)
    if set(params) & {'class_weight', 'class_weights', 'auto_class_weights', 'scale_pos_weight'}:
        raise ValueError('La referencia debe carecer de ponderación explícita')
    extra = {'auto_class_weights': 'Balanced'} if nombre == 'catboost' else {'class_weight': 'balanced'}
    return {**params, **extra}


def pesos(nombre, y):
    n0, n1 = np.bincount(np.asarray(y, dtype=int), minlength=2)
    if not n0 or not n1:
        raise ValueError('Ambas clases deben existir en entrenamiento')
    factor = max(n0, n1) if nombre == 'catboost' else (n0+n1)/2
    return dict(n0=int(n0), n1=int(n1), peso_0=float(factor/n0), peso_1=float(factor/n1))


def seleccion(s):
    if len(s) != len(MODELOS)*(N_CORE+N_G2) or s.duplicated(KEY).any():
        raise ValueError('Se requieren las 105 configuraciones únicas de tuning')
    plan = {}
    for n in MODELOS:
        g = s[(s.modelo == n) & (s.feature_set == FS)]
        if set(g.config) != set(range(1, N_CORE+1)) or not np.isfinite(g.val_roc_auc_mean).all():
            raise ValueError(f'CORE incompleto: {n}')
        plan[n] = g.sort_values(['val_roc_auc_mean','config'], ascending=[False, True]).head(N_G2).config.astype(int).tolist()
        if set(plan[n]) != set(s[(s.modelo == n) & (s.feature_set == 'CORE_G2')].config):
            raise ValueError(f'CORE_G2 no coincide con top CORE: {n}')
    return plan


def preparar(hilos=4):
    """Valida y congela el diseño antes de entrenar. No modifica TUNING."""
    c = json.loads((TUNING/'contrato.json').read_text())
    if contrato(hilos) != c:
        raise ValueError('El contrato original de tuning no coincide; no continuar')
    s = pd.read_csv(CSVS/'13_tuning_resumen.csv')
    e = pd.read_csv(CSVS/'13_estado.csv', dtype={'run_id':str})
    v = pd.read_csv(CSVS/'13_verificacion_oof.csv')
    if len(e) != 105 or e.duplicated(KEY).any() or not e.n_folds.eq(4).all() or e.run_id.nunique() != 105:
        raise ValueError('Tuning no completo o IDs no únicos')
    if len(v) != 420 or v.duplicated(KEY+['fold']).any() or not v.estado.eq('OK').all():
        raise ValueError('Auditoría OOF de tuning incompleta')
    if set(map(tuple,s[KEY].to_numpy())) != set(map(tuple,e[KEY].to_numpy())) or set(map(tuple,s[KEY].to_numpy())) != set(map(tuple,v[KEY].drop_duplicates().to_numpy())):
        raise ValueError('Identidades de tuning inconsistentes')
    if not v.groupby(KEY).fold.apply(lambda x:set(x)==set(ANIOS_CV)).all():
        raise ValueError('Folds de origen incorrectos')
    ids = seleccion(s)
    original = json.loads((TUNING/'plan_core.json').read_text())
    plan = []
    for n in MODELOS:
        if ids[n] != json.loads((TUNING/f'{n}_seleccion_g2.json').read_text()):
            raise ValueError('Selección G2 original no coincide')
        # Recalcular ranking de las 30 configuraciones desde checkpoints, no solo CSV.
        auc = []
        for i in range(1,N_CORE+1):
            params = original[n][i-1]
            for a in ANIOS_CV:
                p = rutas(n,FS,i,a,TUNING)
                r = json.loads(p.read_text())
                if r['parametros'] != params or sha256(p.with_suffix('.npz')) != r['sha256_scores']:
                    raise ValueError(f'Checkpoint original inválido: {p}')
            R,_ = leer_corrida(n,FS,i,TUNING)
            val = R[R.rol.eq('val')].roc_auc.mean()
            csv_auc = s[(s.modelo==n)&(s.feature_set==FS)&(s.config==i)].val_roc_auc_mean.item()
            np.testing.assert_allclose(val,csv_auc,rtol=0,atol=1e-12)
            auc.append((i,val))
        if ids[n] != [i for i,_ in sorted(auc,key=lambda t:(-t[1],t[0]))[:N_G2]]:
            raise ValueError('Ranking desde checkpoints no coincide')
        for rank,i in enumerate(ids[n],1):
            row = e[(e.modelo==n)&(e.feature_set==FS)&(e.config==i)].iloc[0]
            rid = json.loads((TUNING/f'{n}_{FS}_{i:03d}_tracking.json').read_text())['run_id']
            if rid != row.run_id:
                raise ValueError('run_id original no coincide')
            plan.append(dict(modelo=n,feature_set=FS,config=i,ranking=rank,run_id_origen=rid,
                             auc_origen=dict(auc)[i],parametros_origen=original[n][i-1],
                             parametros=ponderar(n,original[n][i-1])))
    nuevo = dict(tuning=c,sha256_plan_core=sha256(TUNING/'plan_core.json'),
                 codigo_balanceo={p:sha256(RAIZ/p) for p in ['src/balanceo.py','src/tracking_tuning.py']},
                 tratamiento=TRATAMIENTO, n_por_modelo=N_G2,
                 criterio='ROC-AUC medio CORE descendente; config ascendente',
                 sha256_fuentes={n:sha256(CSVS/n) for n in ['13_tuning_resumen.csv','13_estado.csv','13_verificacion_oof.csv','13_politica_economica_folds.csv','13_tuning_folds.csv']})
    OUT.mkdir(parents=True,exist_ok=True)
    for p,obj in [(OUT/'contrato.json',nuevo),(OUT/'plan_balanceo.json',plan)]:
        if p.exists() and json.loads(p.read_text()) != obj:
            raise ValueError(f'Contrato/plan de balanceo cambió: {p}; no sobrescribir')
        if not p.exists(): guardar(p,obj)
    return nuevo,plan


def validar_origen(tracking, plan, c):
    padres = {}
    clave = digest(c['tuning'])[:20]
    for p in plan:
        n,i,rid = p['modelo'],p['config'],p['run_id_origen']
        r = tracking.m.get_run(rid); t = r.data.tags
        if (r.info.experiment_id != tracking.exp or r.info.status != 'FINISHED' or t.get('registro_completo') != 'true'
            or t.get('clave_experimental') != f'13-{clave}-{n}-CORE-{i:03d}' or t.get('modelo') != n
            or t.get('feature_set') != FS or not t.get('model_uri')):
            raise ValueError(f'Corrida origen inválida: {rid}')
        padre = t['mlflow.parentRunId']; pr = tracking.m.get_run(padre)
        if (pr.info.status != 'FINISHED' or pr.data.tags.get('registro_completo') != 'true'
            or pr.data.tags.get('clave_experimental') != f'13-{clave}-{n}' or pr.info.experiment_id != tracking.exp):
            raise ValueError(f'Padre original inválido: {padre}')
        if padres.setdefault(n,padre) != padre:
            raise ValueError('Padres inconsistentes')
    if len(set(padres.values())) != len(MODELOS):
        raise ValueError('Se requieren tres padres distintos')
    return padres


def clave_corrida(c,p):
    return f"13-balanceo-{digest(c)[:20]}-{p['modelo']}-CORE-{p['config']:03d}"


def verificar_run(tracking,c,p,rid,padre):
    r = tracking.m.get_run(rid); t = r.data.tags
    if (r.info.experiment_id != tracking.exp or r.info.status != 'FINISHED' or t.get('registro_completo') != 'true'
        or t.get('clave_experimental') != clave_corrida(c,p) or t.get('tratamiento') != TRATAMIENTO
        or t.get('run_id_origen') != p['run_id_origen'] or t.get('mlflow.parentRunId') != padre
        or t.get('feature_set') != FS or t.get('modelo') != p['modelo'] or not t.get('model_uri')):
        raise ValueError(f'Corrida balanceada inválida: {rid}')
    for k,v in p['parametros'].items():
        if r.data.params.get(k) != str(v): raise ValueError(f'Parámetro MLflow no coincide: {rid}, {k}')
    return r


def datos_aux(d):
    return (d[OBJETIVO].astype(int).to_numpy(),d.MARKET_VALUE_IN_EUR.to_numpy(),
            d.FUT_VALOR_EUR.to_numpy(),regla(d),desempate_canonico(d))


def auditar(p,d,folds,aux):
    n,i,params = p['modelo'],p['config'],p['parametros']
    y,v,f,ref,tie = aux
    R,K = leer_corrida(n,FS,i,OUT)
    P=[]; V=[]; W=[]
    for a,(it,iv) in zip(ANIOS_CV,folds):
        path=rutas(n,FS,i,a,OUT); r=json.loads(path.read_text())
        assert r['parametros']==params and sha256(path.with_suffix('.npz'))==r['sha256_scores']
        for k,val in params.items(): assert r['parametros_efectivos'][k]==val, (n,i,k)
        with np.load(path.with_suffix('.npz')) as z:
            assert np.array_equal(z['indices'],iv); s=z['scores']
        assert np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
        assert d.FECHA_MADUREZ.iloc[it].max()<d.VALUATION_DATE.iloc[iv].min()
        row=next(x for x in r['metricas'] if x['rol']=='val')
        eq(evaluar_scores(y[iv],s),row); eq(evaluar_alertas(y[iv],s>=.5,v[iv],f[iv]),row)
        base=dict(modelo=n,feature_set=FS,config=i,fold=a)
        for pol in ['probabilidad','exposicion']:
            for k in rankings(y[iv],s,v[iv],f[iv],ref[iv],tie[iv],politica=pol):
                if pol=='probabilidad':
                    eq({kk:vv for kk,vv in k.items() if kk!='presupuesto'},next(x for x in r['topk'] if x['rol']=='val' and x['presupuesto']==k['presupuesto']))
                P.append(dict(**base,politica=pol,**k))
        V.append(dict(**base,n_val=len(iv),estado='OK'))
        W.append(dict(**base,**pesos(n,y[it])))
    return R,K,pd.DataFrame(P),pd.DataFrame(V),pd.DataFrame(W)


def ejecutar(tracking,hilos=4,modelos=MODELOS):
    c,plan=preparar(hilos)
    padres=validar_origen(tracking,plan,c)
    d,folds=cargar_experimento(); X=entradas(d,FS); aux=datos_aux(d)
    for p in plan:
        n,i=p['modelo'],p['config']
        if n not in modelos: continue
        key=clave_corrida(c,p); track=OUT/f'{n}_{FS}_{i:03d}_tracking.json'
        rid=tracking.completa(key)
        # Checkpoints atómicos por fold; recuperación independiente del registro MLflow.
        for a,(it,iv) in zip(ANIOS_CV,folds):
            fit_fold(n,FS,i,p['parametros'],a,it,iv,d,X,hilos,OUT)
        R,K,P,V,W=auditar(p,d,folds,aux)
        if rid:
            verificar_run(tracking,c,p,rid,padres[n]); print('Recuperada',n,i,flush=True)
        else:
            tags=dict(fase='tuning',familia=FAMILIAS[n],modelo=n,feature_set=FS,
                      tratamiento=TRATAMIENTO,run_id_origen=p['run_id_origen'],
                      artifact_fold='2021', **{'mlflow.parentRunId':padres[n]})
            # No se reabre el padre FINISHED: se vincula al mismo ID por el tag de MLflow.
            with tracking.corrida(key,f'{n}_CORE_BALANCED_{i:03d}',tags) as rid:
                efectivos=json.loads(rutas(n,FS,i,ANIOS_CV[-1],OUT).read_text())['parametros_efectivos']
                tracking.parametros(dict(**efectivos,semilla=SEMILLA,feature_set=FS,config=i,hilos=hilos,
                                         contrato=digest(c)[:20],ranking_origen=p['ranking'],tratamiento=TRATAMIENTO))
                metrics=agregados(R,K)
                for (pol,pre),g in P.groupby(['politica','presupuesto']):
                    for col in ['cobertura_monetaria','perdida_valor_no_alertada_eur','reduccion_no_alertada','recall','precision']:
                        metrics[f'val_{pol}_{pre}_{col}_mean']=g[col].mean()
                tracking.metricas(metrics); tracking.tabla(R,'folds.csv'); tracking.tabla(K,'topk.csv')
                tracking.tabla(P,'politica_economica.csv'); tracking.tabla(W,'pesos_clase.csv')
                tracking.artefactos([OUT/'contrato.json',OUT/'plan_balanceo.json']+[rutas(n,FS,i,a,OUT).with_suffix(ext) for a in ANIOS_CV for ext in ['.json','.npz']])
                m=joblib.load(rutas(n,FS,i,ANIOS_CV[-1],OUT).with_suffix('.joblib'))
                try: tracking.modelo(m,X.iloc[folds[-1][0]]); tracking.fin()
                finally: del m; gc.collect()
            verificar_run(tracking,c,p,rid,padres[n])
        guardar(track,{'run_id':rid}); tracking.exportar(); gc.collect()
    print('Balanceo: ejecución solicitada terminada. Ejecuta 13_informe_balanceo.py.',flush=True)


def informe(tracking,hilos=4):
    c,plan=preparar(hilos); padres=validar_origen(tracking,plan,c)
    d,folds=cargar_experimento(); aux=datos_aux(d)
    M=[]; K=[]; P=[]; V=[]; W=[]; E=[]; S=[]
    for p in plan:
        n,i=p['modelo'],p['config']; path=OUT/f'{n}_{FS}_{i:03d}_tracking.json'
        if not path.exists(): raise RuntimeError(f'Balanceo incompleto: {n} {i}; reanuda antes del informe')
        rid=json.loads(path.read_text())['run_id']; run=verificar_run(tracking,c,p,rid,padres[n])
        R,Q,A,B,C=auditar(p,d,folds,aux)
        a=agregados(R,Q)
        for k in ['val_roc_auc_mean','val_average_precision_mean','val_brier_mean']:
            np.testing.assert_allclose(run.data.metrics[k],a[k],atol=1e-10,rtol=0)
        base=dict(modelo=n,feature_set=FS,config=i,tratamiento=TRATAMIENTO,run_id=rid,run_id_origen=p['run_id_origen'])
        E.append(dict(**base,n_folds=4)); S.append(dict(**base,**a)); M.append(R); K.append(Q); P.append(A); V.append(B); W.append(C)
    E=pd.DataFrame(E); S=pd.DataFrame(S); F=pd.concat(M,ignore_index=True); Q=pd.concat(K,ignore_index=True); P=pd.concat(P,ignore_index=True); V=pd.concat(V,ignore_index=True); W=pd.concat(W,ignore_index=True)
    assert len(E)==15 and E.run_id.nunique()==15 and not set(E.run_id)&set(E.run_id_origen) and len(V)==60
    orig=pd.read_csv(CSVS/'13_tuning_resumen.csv').merge(pd.read_csv(CSVS/'13_estado.csv')[KEY+['run_id']],on=KEY,validate='one_to_one'); orig['tratamiento']='sin_balanceo'
    comp=S.merge(orig.drop(columns=['tratamiento','run_id']),on=KEY,suffixes=('_balanceado','_original'),validate='one_to_one')
    metrics=['val_roc_auc_mean','val_average_precision_mean','val_brier_mean','val_recall_mean','val_precision_mean','val_f1_mean','val_f2_mean','val_tasa_alertas_mean','val_igual_heuristica_cobertura_monetaria_mean','roc_auc_brecha','val_fit_s_mean','val_infer_ms_fila_mean']
    cf=comp[KEY+['run_id','run_id_origen']+[m+suf for m in metrics for suf in ['_original','_balanceado']]].copy()
    for m in metrics: cf['delta_'+m]=cf[m+'_balanceado']-cf[m+'_original']
    fp=F[F.rol.eq('val')].merge(pd.read_csv(CSVS/'13_tuning_folds.csv').query("rol=='val'"),on=KEY+['fold','rol'],suffixes=('_balanceado','_original'),validate='one_to_one')
    for m in ['roc_auc','average_precision','brier','recall','precision','f2','tasa_alertas','cobertura_monetaria']: fp['delta_'+m]=fp[m+'_balanceado']-fp[m+'_original']
    pk=KEY+['fold','politica','presupuesto']; pe=P.merge(pd.read_csv(CSVS/'13_politica_economica_folds.csv'),on=pk,suffixes=('_balanceado','_original'),validate='one_to_one')
    assert len(pe)==480 and pe.k_balanceado.eq(pe.k_original).all()
    for m in ['cobertura_monetaria','perdida_valor_no_alertada_eur','recall','precision','reduccion_no_alertada']: pe['delta_'+m]=pe[m+'_balanceado']-pe[m+'_original']
    econ=P.groupby(KEY+['politica','presupuesto']).agg(cm_mean=('cobertura_monetaria','mean'),cm_std=('cobertura_monetaria','std'),precision_mean=('precision','mean'),recall_mean=('recall','mean'),omitida_total=('perdida_valor_no_alertada_eur','sum'),reduccion_mean=('reduccion_no_alertada','mean')).reset_index()
    total=pd.concat([orig,S],ignore_index=True).sort_values('val_roc_auc_mean',ascending=False)
    assert len(total)==120 and total.run_id.nunique()==120
    for name,df in [('estado',E),('resumen',S),('folds',F),('topk',Q),('politica_folds',P),('politica_resumen',econ),('verificacion_oof',V),('pesos',W),('comparacion',cf),('comparacion_folds',fp),('comparacion_economica',pe),('tuning_consolidado',total)]:
        df.to_csv(CSVS/f'13_balanceo_{name}.csv',index=False)
    tracking.exportar()
    print(cf[KEY+['val_roc_auc_mean_original','val_roc_auc_mean_balanceado','delta_val_roc_auc_mean']].to_string(index=False))
    print('60/60 folds; 15/15 configuraciones balanceadas; 120 configuraciones de tuning consolidadas; 3 padres originales verificados')
    return cf
