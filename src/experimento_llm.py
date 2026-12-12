"""Etapa 12: few-shot manual, diagnóstico separado, nunca holdout."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import OBJETIVO, RAIZ, CSVS
from src.validacion import (CLAVES, ANIOS_CV, PROTOCOLO, SEMILLA, leer_datos,
                            leer_manifiestos, indices_cv, sha256)
from src.baselines import regla, HeuristicaNegocio, COLUMNAS_REGLA
from src.metricas import (evaluar_scores, evaluar_alertas, reduccion_no_alertada,
                          alertas_top_k, PRESUPUESTOS)

ANIO = 2021
SEMILLA_MUESTRA = 7
N_EJEMPLOS_CLASE = 15
N_CONSULTAS_CLASE = 5
OUT = RAIZ / 'outputs/artifacts/llm'
CANDIDATOS = RAIZ / 'outputs/artifacts/candidatos'
MODELOS = ('logistica', 'arbol', 'random_forest', 'hgb', 'xgboost', 'catboost', 'mlp')
FEATURE_SETS = ('CORE', 'CORE_G2')
# Variables CORE, en unidades legibles (valor actual equivale a LOG_MARKET_VALUE_IN_EUR).
LEGIBLES = ['EDAD', 'MARKET_VALUE_IN_EUR', 'DRAWDOWN', 'MESES_DESDE_PICO',
            'LOG_RET_ULTIMA', 'LOG_RET_6M', 'N_VALORACIONES_HIST', 'ANIOS_EN_SERIE',
            'N_TRANSFER_730D', 'VALOR_REL_CLUB_MEDIANO', 'VALOR_REL_LIGA_MEDIANO',
            'PARTIDOS_REGISTRADOS_180D', 'PARTIDOS_REGISTRADOS_365D',
            'GOLES_365D', 'SUST_LESION_365D', 'TIENE_PARTIDOS_365D', 'TIENE_EVENTOS_365D']


def cargar():
    cols = list(dict.fromkeys(CLAVES + ['FECHA_MADUREZ', OBJETIVO, 'FUT_VALOR_EUR']
                             + LEGIBLES + COLUMNAS_REGLA))
    d = leer_datos(usecols=cols)
    split, cv = leer_manifiestos(d)
    d = d.loc[split.split.eq('train')].reset_index(drop=True)
    it, iv = indices_cv(cv)[ANIOS_CV.index(ANIO)]
    if not (d.FECHA_MADUREZ.iloc[it].max() < d.VALUATION_DATE.iloc[iv].min()):
        raise ValueError('El fold no respeta la maduración de etiquetas')
    return d, it, iv


def muestra_balanceada(d, indices, n, rng, excluir=()):
    """Muestra aleatoria estratificada, sin repetir jugadores, semilla fijada."""
    usados = set(excluir)
    elegidos = []
    for clase in (0, 1):
        elegibles = indices[d[OBJETIVO].iloc[indices].to_numpy() == clase]
        grupo = []
        for i in rng.permutation(elegibles):
            jugador = d.PLAYER_ID.iloc[i]
            if jugador in usados:
                continue
            usados.add(jugador)
            grupo.append(int(i))
            if len(grupo) == n:
                break
        if len(grupo) != n:
            raise ValueError('No hay suficientes jugadores distintos en la clase')
        elegidos.extend(grupo)
    return rng.permutation(elegidos)


def tabla_legible(d, indices, prefijo, etiquetada=False):
    x = d.iloc[indices][LEGIBLES].copy().reset_index(drop=True)
    x['DRAWDOWN'] *= 100
    for c in ('LOG_RET_ULTIMA', 'LOG_RET_6M'):
        x[c] = 100 * np.expm1(x[c])
    x = x.rename(columns={'EDAD':'edad', 'MARKET_VALUE_IN_EUR':'valor_eur',
        'DRAWDOWN':'caida_desde_pico_pct', 'MESES_DESDE_PICO':'meses_desde_pico',
        'LOG_RET_ULTIMA':'retorno_ultima_pct', 'LOG_RET_6M':'retorno_6m_pct',
        'N_VALORACIONES_HIST':'n_valoraciones', 'ANIOS_EN_SERIE':'anios_historial',
        'N_TRANSFER_730D':'transferencias_730d', 'VALOR_REL_CLUB_MEDIANO':'ratio_club',
        'VALOR_REL_LIGA_MEDIANO':'ratio_liga', 'PARTIDOS_REGISTRADOS_180D':'registros_180d',
        'PARTIDOS_REGISTRADOS_365D':'registros_365d', 'GOLES_365D':'goles_365d',
        'SUST_LESION_365D':'salidas_lesion_365d', 'TIENE_PARTIDOS_365D':'hay_partidos_365d',
        'TIENE_EVENTOS_365D':'hay_eventos_365d'})
    x.insert(0, 'caso', [f'{prefijo}{i:02d}' for i in range(1, len(x)+1)])
    if etiquetada:
        x['target'] = d[OBJETIVO].iloc[indices].astype(int).to_numpy()
    return x


def construir_prompt(d, it, ejemplos, consultas):
    prevalencia = d[OBJETIVO].iloc[it].mean()
    return f'''Actúa como un clasificador de riesgo de depreciación del valor de mercado de futbolistas.

Objetivo: estima P(Y=1 | características disponibles en la fecha de valoración).
Y=1 si el valor de mercado disminuye al menos un 30 % respecto al actual; Y=0 en caso contrario. El valor futuro es la última valoración observada dentro de la ventana de 90 días antes a 90 días después del aniversario de 12 meses. No es el mínimo de la trayectoria ni el precio real de una transferencia.

Solo usa las características y los ejemplos suministrados. No busques información externa ni intentes identificar a los jugadores. Cada fila es una valoración histórica anonimizada. Los ejemplos etiquetados proceden de un periodo anterior, con etiquetas ya maduras antes de la fecha de evaluación. Los ejemplos se han balanceado deliberadamente (15 positivos y 15 negativos); la prevalencia en el entrenamiento completo es {prevalencia:.4f}. La proporción de casos positivos en las consultas no se proporciona; no impongas una cuota de clases.

Diccionario de columnas:
- edad: años; valor_eur: valor de mercado actual en euros.
- caida_desde_pico_pct: porcentaje que el valor actual está por debajo del máximo histórico hasta la fecha (0 = en el máximo); meses_desde_pico: tiempo desde ese máximo.
- retorno_ultima_pct y retorno_6m_pct: cambio porcentual desde la valoración inmediatamente anterior y desde una valoración histórica próxima a seis meses, respectivamente (negativo = depreciación).
- n_valoraciones, anios_historial: cantidad de valoraciones hasta la fecha y años desde la primera.
- transferencias_730d: transferencias registradas en los últimos 730 días.
- ratio_club y ratio_liga: valor actual dividido por la mediana de valoraciones contemporáneas de otros jugadores del club o liga, respectivamente.
- registros_180d, registros_365d: registros de participación en partidos dentro de esas ventanas; no necesariamente partidos jugados.
- goles_365d: goles registrados; salidas_lesion_365d: sustituciones de salida registradas por lesión (no equivale a historial médico).
- hay_partidos_365d, hay_eventos_365d: indicadores binarios de cobertura de registros. Un conteo cero puede reflejar falta de cobertura; NA significa desconocido, nunca cero por defecto.
- target: etiqueta histórica (solo en los ejemplos).

Devuelve exactamente {len(consultas)} probabilidades numéricas entre 0 y 1, una por línea, en el mismo orden de los casos C01 a C{len(consultas):02d}. Usa punto decimal. No añadas numeración, encabezados, explicaciones ni bloques de código. No devuelvas únicamente etiquetas de clase; estima probabilidades de riesgo.

EJEMPLOS HISTÓRICOS ETIQUETADOS:
{tabla_legible(d, ejemplos, 'E', True).to_csv(index=False, na_rep='NA', float_format='%.6g')}
CASOS A PREDECIR:
{tabla_legible(d, consultas, 'C').to_csv(index=False, na_rep='NA', float_format='%.6g')}'''


def preparar(d, it, iv, out=OUT):
    rng = np.random.default_rng(SEMILLA_MUESTRA)
    consultas = muestra_balanceada(d, iv, N_CONSULTAS_CLASE, rng)
    ejemplos = muestra_balanceada(d, it, N_EJEMPLOS_CLASE, rng,
                                  excluir=d.PLAYER_ID.iloc[consultas])
    prompt = construir_prompt(d, it, ejemplos, consultas)
    contrato = dict(fold=ANIO, semilla_muestra=SEMILLA_MUESTRA,
                    n_ejemplos_clase=N_EJEMPLOS_CLASE, n_consultas_clase=N_CONSULTAS_CLASE,
                    protocolo=json.loads(PROTOCOLO.read_text()),
                    sha256_codigo=sha256(Path(__file__)),
                    ejemplos=ejemplos.tolist(), consultas=consultas.tolist(),
                    sha256_prompt=hashlib.sha256(prompt.encode('utf-8')).hexdigest())
    out.mkdir(parents=True, exist_ok=True)
    m = out/'contrato.json'
    if m.exists() and json.loads(m.read_text()) != contrato:
        raise ValueError('La muestra o el protocolo cambió. Archiva outputs/artifacts/llm antes de regenerar.')
    if (out/'respuestas_llm.txt').exists() and not m.exists():
        raise ValueError('Hay respuestas sin contrato; archívalas antes de generar una muestra nueva.')
    (out/'prompt_llm.txt').write_bytes(prompt.encode('utf-8'))
    m.write_text(json.dumps(contrato, indent=2)+'\n', encoding='utf-8')
    return contrato


def leer_respuestas(path, n):
    lineas = [s.strip() for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
    try:
        scores = np.array([float(s) for s in lineas])
    except ValueError as e:
        raise ValueError('Espera únicamente probabilidades numéricas, una por línea') from e
    if len(scores) != n or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError(f'Espera exactamente {n} probabilidades finitas entre 0 y 1')
    return scores


def cargar_scores(d, iv, consultas, candidatos=CANDIDATOS):
    contrato = json.loads((candidatos/'contrato.json').read_text())
    if contrato['protocolo'] != json.loads(PROTOCOLO.read_text()):
        raise ValueError('El contrato OOF no coincide con el protocolo actual')
    posiciones = pd.Index(iv).get_indexer(consultas)
    if (posiciones < 0).any():
        raise ValueError('Consulta fuera del fold de validación')
    res = {}
    for nombre in MODELOS:
        for fs in FEATURE_SETS:
            p = candidatos/f'{nombre}_{fs}_{ANIO}.npz'
            if not p.exists() or not p.with_suffix('.json').exists():
                raise FileNotFoundError(f'Falta OOF de {nombre}/{fs}/{ANIO}. Completa etapa 11 primero.')
            r = json.loads(p.with_suffix('.json').read_text())
            val = next(x for x in r['metricas'] if x['rol']=='val')
            if (val['modelo'], val['feature_set'], val['fold']) != (nombre, fs, ANIO):
                raise ValueError(f'Metadatos OOF incorrectos: {p}')
            with np.load(p, allow_pickle=False) as z:
                s = z['scores']
                if not np.array_equal(z['indices'], iv) or s.shape != iv.shape:
                    raise ValueError(f'Índices OOF incorrectos: {p}')
                if not np.isfinite(s).all() or not ((s>=0)&(s<=1)).all():
                    raise ValueError(f'Scores OOF inválidos: {p}')
                # Reconciliar AUC/AP/Brier completos antes de extraer submuestra.
                for k,v in evaluar_scores(d[OBJETIVO].iloc[iv], s).items():
                    if not np.isclose(v, val[k], rtol=1e-8, atol=1e-9):
                        raise ValueError(f'Métrica OOF inconsistente: {p}: {k}')
                res[(nombre,fs)] = s[posiciones]
    return res


def comparar(d, it, consultas, scores_llm, convencionales):
    q = d.iloc[consultas]
    y, v, f = q[OBJETIVO].astype(int).to_numpy(), q.MARKET_VALUE_IN_EUR.to_numpy(), q.FUT_VALOR_EUR.to_numpy()
    ref = regla(q)
    base = evaluar_alertas(y, ref, v, f)
    desempate = pd.util.hash_pandas_object(q[CLAVES].assign(semilla=SEMILLA), index=False).to_numpy()
    h = HeuristicaNegocio().fit(d.iloc[it], d[OBJETIVO].iloc[it])
    prior = np.repeat(d[OBJETIVO].iloc[it].mean(), len(q))
    scores = {('dummy','CORE'): prior, ('heuristica','regla'): h.predict_proba(q)[:,1],
              **convencionales, ('llm','LEGIBLES'): scores_llm}
    metricas, topk, pred = [], [], []
    for (nombre,fs),s in scores.items():
        a = ref if nombre=='heuristica' else (s>=.5).astype(int)
        b = evaluar_alertas(y,a,v,f)
        info = dict(modelo=nombre, feature_set=fs, fold=ANIO, n=len(q), prevalencia=float(y.mean()))
        metricas.append(dict(**info, **evaluar_scores(y,s), **b,
            reduccion_no_alertada=reduccion_no_alertada(b['perdida_valor_no_alertada_eur'],base['perdida_valor_no_alertada_eur'])))
        for tag,k in [(f'top_{int(p*100)}', int(np.ceil(p*len(q)))) for p in PRESUPUESTOS]+[('igual_heuristica',int(ref.sum()))]:
            aa = ref if nombre=='heuristica' and tag=='igual_heuristica' else alertas_top_k(s,k,desempate)
            r = evaluar_alertas(y,aa,v,f)
            topk.append(dict(**info,presupuesto=tag,k=k,**r,
                reduccion_no_alertada=reduccion_no_alertada(r['perdida_valor_no_alertada_eur'],base['perdida_valor_no_alertada_eur']) if tag=='igual_heuristica' else np.nan))
        for i,(score,alerta) in enumerate(zip(s,a)):
            pred.append(dict(**info,caso=f'C{i+1:02d}',target=y[i],score=float(score),alerta=int(alerta)))
    return pd.DataFrame(metricas),pd.DataFrame(topk),pd.DataFrame(pred)


def evaluar(d,it,iv,modelo_llm,tiempo_s=None,out=OUT,csvs=CSVS):
    # Reconstruye la muestra y exige que sea idéntica antes de leer respuestas.
    if not (out/'contrato.json').exists() or not (out/'prompt_llm.txt').exists():
        raise FileNotFoundError('Ejecuta primero generar')
    guardado = json.loads((out/'contrato.json').read_text())
    if sha256(out/'prompt_llm.txt') != guardado['sha256_prompt']:
        raise ValueError('El prompt fue modificado')
    c = preparar(d,it,iv,out)
    consultas = np.asarray(c['consultas'])
    s = leer_respuestas(out/'respuestas_llm.txt',len(consultas))
    convencionales = cargar_scores(d,iv,consultas)
    m,k,p = comparar(d,it,consultas,s,convencionales)
    m['tiempo_inferencia_manual_s'] = np.nan
    m.loc[m.modelo.eq('llm'),'tiempo_inferencia_manual_s'] = tiempo_s if tiempo_s is not None else np.nan
    csvs.mkdir(parents=True,exist_ok=True)
    m.to_csv(csvs/'12_llm_metricas.csv',index=False)
    k.to_csv(csvs/'12_llm_topk.csv',index=False)
    p.to_csv(csvs/'12_llm_predicciones.csv',index=False)
    q=d.iloc[consultas][CLAVES+[OBJETIVO,'MARKET_VALUE_IN_EUR','FUT_VALOR_EUR']].copy()
    q.insert(0,'caso',[f'C{i+1:02d}' for i in range(len(q))])
    q.to_csv(csvs/'12_llm_muestra_auditoria.csv',index=False)
    meta=dict(modelo_llm=modelo_llm,tiempo_inferencia_manual_s=tiempo_s,fold=ANIO,
              sha256_prompt=c['sha256_prompt'],sha256_respuestas=sha256(out/'respuestas_llm.txt'),
              n_consultas=len(q),n_ejemplos=len(c['ejemplos']),
              scores_solo_binarios=bool(np.isin(s,[0,1]).all()),
              comparacion='OOF etapa 11; misma muestra; 17 variables legibles LLM frente a CORE/CORE_G2',
              tracking='no_registrado',holdout_evaluado=False)
    (out/'evaluacion.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(m[['modelo','feature_set','roc_auc','average_precision','recall','precision','f1','f2','brier','cobertura_monetaria']].to_string(index=False))
    return m,k,p
