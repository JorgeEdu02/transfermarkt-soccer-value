"""Random search congelada; 30 configuraciones distintas por algoritmo."""
import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import ParameterSampler

MODELOS = ('hgb', 'catboost', 'random_forest')
N_CORE = 30
N_G2 = 5
ESPACIOS = {
    'hgb': dict(learning_rate=loguniform(.01,.2), max_iter=[100,200,300,500],
                max_leaf_nodes=[7,15,31,63], min_samples_leaf=[20,40,80,160],
                l2_regularization=loguniform(.01,20)),
    'catboost': dict(iterations=[300,500,750,1000],depth=[4,5,6,7,8],
                     learning_rate=loguniform(.01,.15),l2_leaf_reg=loguniform(.1,30),
                     random_strength=loguniform(.1,5)),
    'random_forest': dict(n_estimators=[100,200,300],max_depth=[8,12,16,24,32,None],
                          min_samples_split=[2,5,10,20],min_samples_leaf=[1,2,5,10,20,50],
                          max_features=['sqrt',.1,.2,.4,.6]),
}

def configuraciones(nombre, n=N_CORE, semilla=42):
    """L2 HGB: mezcla explícita 20% masa en cero y 80% loguniforme."""
    rng=np.random.RandomState(semilla+MODELOS.index(nombre))
    resultados=[]
    vistos=set()
    for p in ParameterSampler(ESPACIOS[nombre], n_iter=n, random_state=rng):
        p={k:v.item() if isinstance(v,np.generic) else v for k,v in p.items()}
        if nombre=='hgb' and rng.rand()<.2: p['l2_regularization']=0.0
        clave=tuple(sorted(p.items()))
        if clave in vistos: raise RuntimeError('Configuración duplicada')
        vistos.add(clave); resultados.append(p)
    return resultados
