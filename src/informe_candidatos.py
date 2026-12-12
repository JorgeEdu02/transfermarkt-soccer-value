"""Informe generado a partir de evidencia real (también admite ejecución parcial)."""
import json
import pandas as pd
import numpy as np
from src.config import RAIZ, CSVS, FIGS
from src.modelos import FAMILIAS
from src.pipeline import FEATURE_SETS
from src.validacion import ANIOS_CV


def generar():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r=pd.read_csv(CSVS/'11_candidatos_resumen.csv')
    completos=r[r.n_folds.eq(len(ANIOS_CV))].copy()
    completos['etiqueta']=completos.modelo+' / '+completos.feature_set
    f=pd.read_csv(CSVS/'11_candidatos_folds.csv')
    b=pd.read_csv(CSVS/'10_baselines_resumen.csv').set_index('modelo')
    k=pd.read_csv(CSVS/'11_candidatos_topk_resumen.csv')
    g=pd.read_csv(CSVS/'11_comparacion_g2.csv')
    if not completos.empty:
        a=completos.sort_values('roc_auc_mean'); fig,ax=plt.subplots(figsize=(9,max(3,len(a)*.38+1.5)))
        ax.barh(a.etiqueta,a.roc_auc_mean,xerr=a.roc_auc_std,capsize=3); ax.axvline(b.loc['heuristica','roc_auc_mean'],ls='--',label='Heurística'); ax.axvline(.5,ls=':',label='Dummy'); ax.set_xlim(.45,1); ax.set_xlabel('ROC-AUC medio ± SD muestral'); ax.legend(); fig.tight_layout(); fig.savefig(FIGS/'11_roc_auc.png',dpi=160); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(completos.roc_auc_mean,completos.igual_heuristica_cobertura_monetaria_mean); ax.axvline(b.loc['heuristica','roc_auc_mean'],ls='--'); ax.axhline(b.loc['heuristica','cobertura_monetaria_mean'],ls='--');
        for row in completos.itertuples(): ax.annotate(row.etiqueta,(row.roc_auc_mean,row.igual_heuristica_cobertura_monetaria_mean),fontsize=7,xytext=(4,3),textcoords='offset points')
        ax.set_xlabel('ROC-AUC medio'); ax.set_ylabel('Cobertura monetaria a igual K'); fig.tight_layout(); fig.savefig(FIGS/'11_tecnica_negocio.png',dpi=160); plt.close(fig)
    if not completos.empty:
        v=f[f.rol.eq('val')].merge(completos[['modelo','feature_set']],on=['modelo','feature_set'])
        fig,ax=plt.subplots(figsize=(9,5))
        for (modelo,fs),gg in v.groupby(['modelo','feature_set']):
            ax.plot(gg.fold,gg.roc_auc,marker='o',label=modelo+'/'+fs,linestyle='-' if fs=='CORE' else '--')
        ax.set_xticks(list(ANIOS_CV)); ax.set_ylabel('ROC-AUC'); ax.set_xlabel('Año de validación'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(FIGS/'11_auc_temporal.png',dpi=160); plt.close(fig)
        kk=k[k.rol.eq('val') & k.presupuesto.isin(['top_10','top_20','top_30'])].merge(completos[['modelo','feature_set']],on=['modelo','feature_set'])
        fig,ax=plt.subplots(figsize=(9,5))
        for (modelo,fs),gg in kk.groupby(['modelo','feature_set']):
            ax.plot([int(x.split('_')[1]) for x in gg.presupuesto],gg.cobertura_monetaria_mean,marker='o',label=modelo+'/'+fs,linestyle='-' if fs=='CORE' else '--')
        bk=pd.read_csv(CSVS/'10_baselines_topk_resumen.csv'); bk=bk[bk.modelo.eq('heuristica') & bk.presupuesto.str.startswith('top_')]
        ax.plot([int(x.split('_')[1]) for x in bk.presupuesto],bk.cobertura_monetaria_mean,marker='x',color='black',lw=2,label='Heurística')
        ax.set_xticks([10,20,30]); ax.set_xlabel('Presupuesto de alertas (%)'); ax.set_ylabel('Cobertura monetaria media'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(FIGS/'11_cobertura_topk.png',dpi=160); plt.close(fig)
    filas=[]
    for nombre in FAMILIAS:
        for fs in FEATURE_SETS:
            row=r[(r.modelo==nombre)&(r.feature_set==fs)]
            n=int(row.n_folds.iloc[0]) if len(row) else 0
            filas.append(dict(modelo=nombre,feature_set=fs,folds_completos=n,estado='completo' if n==4 else 'pendiente'))
    estado=pd.DataFrame(filas); estado.to_csv(CSVS/'11_estado.csv',index=False)
    n=int(estado.folds_completos.sum()); total=len(FAMILIAS)*len(FEATURE_SETS)*len(ANIOS_CV)
    checks=[json.loads(p.read_text()) for p in (RAIZ/'outputs/artifacts/candidatos').glob('*_20*.json')]
    avisos=sum(bool(c['avisos']) for c in checks)
    columnas=['modelo','feature_set','roc_auc_mean','roc_auc_std','average_precision_mean','roc_auc_brecha','igual_heuristica_cobertura_monetaria_mean','fit_s_mean','infer_s_mean']
    def tabla(df):
        return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(str(x) for x in row)+' |' for row in df.itertuples(index=False,name=None))
    md=f'''# 11 — Comparación de modelos candidatos

## Qué calculamos

Objetivo H12_U30 ±90, misma OBT 08, split y cuatro folds congelados (2018–2021); purga por maduración estricta. Dos conjuntos CORE (49) y CORE_G2 (53). Preprocesamiento íntegro dentro de Pipeline, ajustado de nuevo en cada fold. La selección supervisada previa usó todo el desarrollo, limitación aceptada y documentada: CV potencialmente optimista. No se evalúa holdout. Sin ponderación, resampling ni tuning. Umbral diagnóstico >=0,5; ranking por probabilidad y hash fijo. Métricas completas de etapa 10, reducción monetaria contra la regla a igual presupuesto, medias no ponderadas y SD muestral por fold. Los tiempos incluyen preprocesamiento y predict_proba por lote, no lectura ni cálculo de métricas. La cobertura no equivale a ahorro realizado; hay observaciones repetidas por jugador.

## Por qué estos modelos

| Algoritmo | Hipótesis | Configuración inicial |
|---|---|---|
| Logística | Relaciones aditivas en log-odds y referencia simple | L2, C=1, max_iter=100 |
| Árbol | Reglas no lineales; riesgo de varianza | Sin poda ni límite de profundidad |
| Random Forest | Bagging para reducir varianza | 100 árboles |
| HGB | Boosting eficiente por histogramas | 100 iteraciones, early_stopping=False |
| XGBoost | Boosting regularizado | Defaults, tree_method=hist |
| CatBoost | Competidor boosting | Defaults CPU, categorías one-hot comunes; no variante nativa |
| MLP | Interacciones continuas y alternativa neuronal | 100 neuronas ReLU, Adam, max_iter=200, early_stopping=False |

La evidencia de van Arem, Goes-Smit y Söhl (2025), *Forecasting the Future Development in Quality and Value of Professional Football Players*, https://doi.org/10.3390/app15168916, pp. 18–21, figuras 8 y 10, favorece Random Forest en regresión ETV y también XGBoost. No es evidencia directa de nuestro target binario. Grinsztajn et al. (2022), *Why do tree-based models still outperform deep learning on typical tabular data?*, y McElfresh et al. (2023), *When Do Neural Nets Outperform Boosted Trees on Tabular Data?*, justifican comparar árboles y redes en datos tabulares. Huyen (2022), *Designing Machine Learning Systems*, cap. 5, apoya comenzar con modelos sencillos y contrastar coste y calidad. El reporte del compañero (https://github.com/sebsilvag02-consultant/PSET3datascience/blob/main/reportes/reporte_preparacion_validacion.md) es un antecedente de CatBoost, no una comparación directa: target, features, métrica de selección y folds son diferentes. Los scripts antiguos también usan otro target y seleccionan por test; no se reutiliza esa lógica.

## Qué obtuvimos

**{n}/{total} ajustes completos.** Solo las configuraciones con cuatro folds aparecen en el ranking siguiente. Los CSV mantienen el detalle de los folds parciales; no se selecciona un ganador con evidencia incompleta. {avisos} ajustes registran avisos de entrenamiento; ver JSON individuales.

{tabla(completos[columnas].round(5))}

Referencia: Dummy ROC-AUC 0,5000; heurística ROC-AUC 0,6360, AP 0,3197 y CM a igual K 46,70%.

### Métricas a umbral diagnóstico de 0,5

{tabla(completos[['modelo','feature_set','recall_mean','precision_mean','f1_mean','f2_mean','brier_mean','tasa_alertas_mean','cobertura_monetaria_mean','perdida_valor_no_alertada_eur_mean']].round(4))}

### Comparación a igual presupuesto

{tabla(completos[['modelo','feature_set','igual_heuristica_cobertura_monetaria_mean','igual_heuristica_reduccion_no_alertada_mean']].round(5))}

### Efecto G2

{tabla(g.round(6))}

La diferencia pareada se calcula sobre los mismos cuatro años. Una diferencia menor que la variabilidad entre folds no demuestra una mejora robusta. No se decide G2 únicamente por una diferencia marginal.

## Qué implica y qué proponemos

'''
    if not completos.empty:
        a=completos.sort_values('roc_auc_mean',ascending=False).iloc[0]; c=completos.sort_values('igual_heuristica_cobertura_monetaria_mean',ascending=False).iloc[0]
        md+=f'Entre las configuraciones completas, {a.modelo}/{a.feature_set} obtiene el mayor ROC-AUC ({a.roc_auc_mean:.4f}); {c.modelo}/{c.feature_set} obtiene la mayor cobertura monetaria a igual K ({c.igual_heuristica_cobertura_monetaria_mean:.2%}). Estos resultados son de CV, no de test.\n\n'
    md+='No se inicia tuning ni se fija el umbral final hasta contar con todas las configuraciones completas. MLflow se pospone por decisión del equipo; no se han registrado runs. LLM permanece separado en 12. CatBoost 1.2.8 requiere el adaptador de compatibilidad de `src/modelos.py` para sklearn 1.8; la corrección no modifica el algoritmo. El registro de la migración de contrato se conserva en `outputs/artifacts/candidatos/compatibilidad_catboost.json`. No se serializan los 56 modelos intermedios; los checkpoints conservan parámetros, avisos, métricas y scores OOF para auditoría.\n\n## Reproducción\n\n`python scripts/11_modelos_candidatos.py` reanuda las configuraciones faltantes con el contrato exacto. `python scripts/11_informe.py` regenera las figuras y este informe desde la evidencia.\n'
    (RAIZ/'docs/11_modelos_candidatos.md').write_text(md)
    return estado
