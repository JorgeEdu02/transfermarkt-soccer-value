"""Desempate canónico (microsegundos), preserva contratos históricos 10–12."""
import numpy as np
import pandas as pd
from src.validacion import SEMILLA
from src.metricas import evaluar_alertas, alertas_top_k, reduccion_no_alertada, PRESUPUESTOS

def desempate_canonico(d):
    claves=pd.DataFrame({'PLAYER_ID':d.PLAYER_ID.astype('int64'),
                        'VALUATION_DATE':pd.to_datetime(d.VALUATION_DATE).astype('datetime64[us]').astype('int64'),
                        'semilla':np.int64(SEMILLA)},index=d.index)
    return pd.util.hash_pandas_object(claves,index=False).to_numpy()

def rankings(y,s,v,f,ref,desempate,politica='probabilidad',regla_literal=False):
    base=evaluar_alertas(y,ref,v,f)['perdida_valor_no_alertada_eur']
    z=np.asarray(s,dtype=float)
    if politica=='exposicion': z=z*np.asarray(v,dtype=float)
    elif politica!='probabilidad': raise ValueError(politica)
    salida=[]
    for tag,k in [(f'top_{int(q*100)}',int(np.ceil(q*len(y)))) for q in PRESUPUESTOS]+[('igual_heuristica',int(np.sum(ref)))]:
        a=ref if regla_literal and tag=='igual_heuristica' else alertas_top_k(z,k,desempate)
        r=evaluar_alertas(y,a,v,f)
        salida.append(dict(presupuesto=tag,k=k,**r,reduccion_no_alertada=reduccion_no_alertada(r['perdida_valor_no_alertada_eur'],base) if tag=='igual_heuristica' else np.nan))
    return salida
