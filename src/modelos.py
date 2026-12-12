"""Candidatos aprobados: defaults salvo semilla, recursos y early stopping."""
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from src.validacion import SEMILLA
from sklearn.base import ClassifierMixin, BaseEstimator
from catboost import CatBoostClassifier


class CatBoostCompatible(CatBoostClassifier, ClassifierMixin, BaseEstimator):
    """Adaptador de tags de sklearn 1.8, sin cambiar el algoritmo CatBoost."""
    def __sklearn_is_fitted__(self):
        return self.is_fitted()

FAMILIAS = {'logistica':'lineal_regularizado','arbol':'arbol_individual','random_forest':'bagging','hgb':'boosting','xgboost':'boosting','catboost':'boosting','mlp':'red_neuronal'}


def crear_modelo(nombre, hilos=4):
    if nombre == 'logistica': return LogisticRegression(random_state=SEMILLA)
    if nombre == 'arbol': return DecisionTreeClassifier(random_state=SEMILLA)
    if nombre == 'random_forest': return RandomForestClassifier(random_state=SEMILLA,n_jobs=hilos)
    if nombre == 'hgb': return HistGradientBoostingClassifier(random_state=SEMILLA,early_stopping=False)
    if nombre == 'xgboost':
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=SEMILLA,n_jobs=hilos,tree_method='hist')
    if nombre == 'catboost':
        return CatBoostCompatible(random_seed=SEMILLA,thread_count=hilos,verbose=False,allow_writing_files=False)
    if nombre == 'mlp': return MLPClassifier(random_state=SEMILLA,early_stopping=False)
    raise ValueError(f'Modelo desconocido: {nombre}')
