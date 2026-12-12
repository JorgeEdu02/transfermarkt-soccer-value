"""MLflow real, reanudación por identidad de corrida; no se inventan run IDs."""
import json, math, os, tempfile, time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from src.config import RAIZ, PROCESADOS
from src.tracking import EXPERIMENTO, commit_git

class Tracking:
    def __init__(self):
        import mlflow
        import mlflow.sklearn
        self.m=mlflow
        mlflow.set_tracking_uri(os.getenv('MLFLOW_TRACKING_URI','http://localhost:5000'))
        self.exp=mlflow.set_experiment(EXPERIMENTO).experiment_id
        self.protocolo=json.loads((PROCESADOS/'09_protocolo.json').read_text())
        self._registros = {}
    def buscar(self, clave):
        r=self.m.search_runs(experiment_ids=[self.exp],filter_string=f"tags.clave_experimental = '{clave}'",output_format='list')
        if len(r)>1: raise RuntimeError(f'Corridas duplicadas para {clave}')
        return r[0] if r else None
    def completa(self,clave):
        r=self.buscar(clave)
        return r.info.run_id if r and r.info.status=='FINISHED' and r.data.tags.get('registro_completo')=='true' else None
    @contextmanager
    def corrida(self,clave,nombre,tags,nested=False):
        r=self.buscar(clave)
        kwargs={'run_id':r.info.run_id,'nested':nested} if r else {'run_name':nombre,'nested':nested,'experiment_id':self.exp,'tags':{'clave_experimental':clave}}
        # Un step nuevo por intento evita que log_model recopie métricas de intentos previos.
        step = int(r.data.tags.get('registro_step', '0')) + 1 if r else 0
        with self.m.start_run(**kwargs) as run:
            rid = run.info.run_id
            self._registros[rid] = {'step': step, 'metricas': {}, 'model_id': None}
            try:
                self.m.set_tags({'git_commit':commit_git(),'holdout_evaluado':'false',**tags,
                                 'registro_step':str(step),'registro_completo':'false'})
                yield rid
            finally:
                self._registros.pop(rid, None)
    def _registro(self):
        rid = self.m.active_run().info.run_id
        return rid, self._registros[rid]
    def parametros(self,params):
        self.m.log_params({**{k:str(v) for k,v in self.protocolo.items()},'tabla_origen':'fact_player_valuation + Gold (OBT ML)',**{k:str(v) for k,v in params.items()}})
    def metricas(self,metrics):
        _, registro = self._registro()
        registro['metricas'].update({k:float(v) for k,v in metrics.items() if isinstance(v,(int,float,np.number)) and math.isfinite(float(v))})
    def tabla(self,df,nombre):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/nombre; df.to_csv(path,index=False); self.m.log_artifact(str(path))
    def artefactos(self,paths):
        for p in paths: self.m.log_artifact(str(p))
    def modelo(self,modelo,X):
        from mlflow.models import infer_signature
        # Firma sobre probabilidades, para reproducir ROC-AUC; pipeline incluye preparación.
        ejemplo=X.head(5).copy()
        signature=infer_signature(ejemplo,modelo.predict_proba(ejemplo))
        _, registro = self._registro()
        info=self.m.sklearn.log_model(modelo,name='modelo',step=registro['step'],serialization_format='cloudpickle',signature=signature,input_example=ejemplo,
            pyfunc_predict_fn='predict_proba',code_paths=[str(RAIZ/'src')],
            pip_requirements=[s.strip() for s in (RAIZ/'requirements.txt').read_text().splitlines() if s.strip() and not s.startswith('#')])
        if not info.model_id:
            raise RuntimeError('MLflow no devolvió model_id; verifica la versión del cliente y servidor')
        registro['model_id'] = info.model_id
        self.m.set_tag('model_uri',info.model_uri)
        return info.model_uri
    def fin(self):
        # Primero se registra el modelo; después se escriben las métricas una sola vez.
        # El model_id explícito vincula métricas al modelo sin recopia automática.
        from mlflow.entities import Metric
        rid, registro = self._registro()
        timestamp = time.time_ns() // 1_000_000
        metrics = [Metric(key=k,value=v,timestamp=timestamp,step=registro['step'],
                          run_id=rid,model_id=registro['model_id'])
                   for k,v in registro['metricas'].items()]
        if metrics:
            self.m.MlflowClient().log_batch(run_id=rid, metrics=metrics, synchronous=True)
        self.m.set_tag('registro_completo','true')
    def exportar(self): self.m.search_runs(experiment_ids=[self.exp]).to_csv(RAIZ/'docs'/'corridas.csv',index=False)

def agregados(R,K):
    salida={}
    for rol,g in R.groupby('rol'):
        for c in g.select_dtypes('number'):
            if c in ['fold','n','config']: continue
            salida[f'{rol}_{c}_mean']=g[c].mean(); salida[f'{rol}_{c}_std']=g[c].std()
            for _,r in g.iterrows(): salida[f'{rol}_{c}_{r.fold}']=r[c]
    for (rol,p),g in K.groupby(['rol','presupuesto']):
        for c in ['recall','precision','cobertura_monetaria','perdida_valor_no_alertada_eur','reduccion_no_alertada','tasa_alertas']:
            salida[f'{rol}_{p}_{c}_mean']=g[c].mean(); salida[f'{rol}_{p}_{c}_std']=g[c].std()
    salida['roc_auc_brecha']=salida['train_roc_auc_mean']-salida['val_roc_auc_mean']
    return salida
