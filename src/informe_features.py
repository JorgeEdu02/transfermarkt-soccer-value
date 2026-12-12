"""Documentación y roles de las columnas. Generados desde los CSV de evidencia de 07."""
import pandas as pd
from .config import CSVS, RAIZ


def main():
    der=pd.read_csv(CSVS/'07_diccionario_derivadas.csv'); allf=pd.read_csv(CSVS/'07_diccionario_features.csv')
    # Snapshot actual no garantiza que estos atributos fueran los registrados en cada t histórica.
    conditional=set(['HEIGHT_IN_CM','FOOT','POSITION','SUB_POSITION','COUNTRY_OF_CITIZENSHIP','PAIS_NACIMIENTO_DISTINTO','CIUDADANIA_DISTINTA_LIGA','LIGA_CUBIERTA_DIM','CLUB_CUBIERTO_DIM','PAIS_COMPETICION','TIPO_COMPETICION','SUBTIPO_COMPETICION','CONFEDERACION']) | set(c for c in der.feature if c.startswith('EDAD_X_'))
    for df in (der,allf):
        df.loc[df.feature.isin(conditional),'rol']='candidata condicionada: snapshot no historizado; excluir por defecto de evaluación estricta'
        df.loc[df.feature.isin(conditional),'disponibilidad']=df.loc[df.feature.isin(conditional),'disponibilidad'].astype(str)+'; no certificada retrospectivamente'
    der.to_csv(CSVS/'07_diccionario_derivadas.csv',index=False); allf.to_csv(CSVS/'07_diccionario_features.csv',index=False)
    s=pd.read_csv(CSVS/'07_resumen.csv').iloc[0]; seg=pd.read_csv(CSVS/'07_segmentos.csv'); ev=der.set_index('feature'); tr=pd.read_csv(CSVS/'07_transformaciones.csv').iloc[0]
    def num(v): return '—' if pd.isna(v) else f'{v:.3f}'
    def rows(df):
        return '\n'.join('| '+' | '.join(str(v).replace('|','\\|').replace('\n',' ') for v in row)+' |' for row in df.itertuples(index=False,name=None))
    doc=f'''# 07 — Ingeniería de características

Entrada: `06_dataset_depurado.csv`. Salida: `07_dataset_features.csv`, {int(s.filas):,} filas, {int(s.columnas_base)} columnas originales y {int(s.derivadas)} derivadas ({int(s.columnas_total)} totales). Se conservan {int(s.etiquetas):,} etiquetas disponibles, incluidas las provisionales. No se filtran filas ni se asignan splits.

## Método

Se materializan transformaciones deterministas de información histórica. Las asociaciones se calculan únicamente sobre {int(s.desarrollo_etiquetado):,} filas maduras etiquetadas de desarrollo (desde 2014-01-01, madurez < 2023-07-01), con {int(s.positivos):,} positivos. No se entrena un modelo ni se usa el target de otros periodos para elegir features. Correlaciones Pearson y Spearman por pares válidos; prevalencia en grupos bajo/alto: ≤Q1 y ≥Q3 (binarias: mínimo y máximo); si los cortes coinciden, no se comparan grupos solapados. Se reportan n, cobertura y límites. Asociaciones descriptivas, no mejoras de modelo demostradas.

## Evidencia, interpretación y decisión

| Qué calculamos | Qué obtuvimos | Qué implica | Qué proponemos |
|---|---|---|---|
'''
    def band(c):
        a=seg[seg.feature==c]; return '; '.join(f'{r.rango}: {r.prevalencia_pct:.2f}% (n={r.n})' for r in a.itertuples())
    doc+=rows(pd.DataFrame([
        ['Retorno 12M: V/V_prev−1',band('RET_12M'),'La trayectoria diferencia jugadores con igual valor actual.','Probar retornos 6/12/18M y última valoración; comparar con log-retornos.'],
        ['Variación minutos 180D: M_rec/M_ant−1',band('VAR_MINUTOS_180D'),'Pérdida de participación observada se asocia con riesgo; cobertura incompleta.','Probar variaciones y diferencias absolutas en 180/365D.'],
        ['Valor / mediana de club',band('VALOR_REL_CLUB_MEDIANO'),'El contexto económico modifica el significado de un valor absoluto.','Probar ratios club/liga y comparar con valores absolutos.'],
        ['Drawdown: 1−V/pico',band('DRAWDOWN'),'Distancia al pico histórico describe situación de carrera.','Evaluar junto con retornos.'],
        ['Disponibilidad de minutos 365D',band('TIENE_MINUTOS_365D'),'La ausencia de registros se asocia con una población distinta.','Distinguir nulo de cero; evaluar indicadores de cobertura.'],
        ['Edad²',band('EDAD_CUADRADA'),'La edad no tiene efecto uniforme.','Evaluar término cuadrático junto a edad, especialmente en modelos lineales; interacciones de posición condicionadas a disponibilidad.'],
        ['log(1+valor)',f'Asimetría {tr.asimetria_original:.2f} → {tr.asimetria_log:.2f}','Comprime extremos válidos sin eliminar filas.','Comparar escala original y logarítmica; no duplicar automáticamente en modelo final.']]))+'\n'
    doc+='''
## Inferencia y codificación

- Las valoraciones retrospectivas y sus fechas proceden de 05; se incluyen los cambios hasta t. Los partidos, eventos y transferencias se restringen a fecha estrictamente anterior a t. El contexto de mercado utiliza una valoración por jugador de hasta 365 días, excluye al jugador evaluado. Asumimos fecha del registro como aproximación de disponibilidad; Gold no contiene fecha de publicación/ingesta histórica.
- Las tasas deportivas utilizan numerador y denominador de los mismos registros válidos. Mínimo de 270 minutos para tasas por 90 (criterio previo, no optimizado). No hay división por cero; denominadores no positivos o datos faltantes producen NULL. No se imputan minutos desconocidos con cero. Cero en conteo indica cero registros observados, no ausencia real. El indicador de coste cero no implica necesariamente agente libre. No recortamos ratios de participación por prórroga o cobertura.
- Aplicados: log1p para montos no negativos, log-retornos para valores positivos, binarias 0/1, codificación cíclica de mes (seno/coseno) e interacciones edad por posición con taxonomía fija. Para las categóricas restantes: OneHotEncoder(handle_unknown="ignore") e imputación de categoría desconocida dentro de Pipeline/ColumnTransformer, ajustados solo en train (etapa 09). No se aprende vocabulario global, media, mediana o escalado en 07. Los originales se conservan para comparar variantes.
- Los campos futuros, fechas auxiliares, target, estados e identificadores de jugador/club no son X. Mes original y año quedan auxiliares por defecto; mes cíclico es candidato. El perfil de snapshot (posición, altura, pie, ciudadanía) y atributos de dimensiones no historizados no certifican disponibilidad en t: se marcan condicionados y se excluyen por defecto en evaluación estricta; solo reevaluar con evidencia histórica. Fecha de nacimiento/país de nacimiento se tratan como atributos estables; edad se calcula en t. Los indicadores de presencia en dimensiones del snapshot son condicionados. La depuración 06 se hizo con atributos snapshot, limitación de la población histórica.
- La tabla 07_diccionario_features.csv cubre todas las columnas, roles y codificaciones; la tabla 07_diccionario_derivadas.csv contiene definición, insumos, disponibilidad, cobertura y evidencia de cada derivada. No se selecciona por correlación marginal. Las transformaciones monótonas (log, log-retorno, edad²) no añaden información en sentido estricto, pueden facilitar ciertas familias de modelos. Su aporte incremental se medirá con la misma CV de entrenamiento.

## Catálogo completo de derivadas

Para cada feature, n es el número de pares válidos con el target en desarrollo; ρ = Spearman; las últimas dos cifras son prevalencia en grupo bajo/alto. Los CSV incluyen Pearson, tamaños y cortes exactos, cobertura y asimetría. Una evidencia débil, constante o nula queda explícita; no se declara utilidad donde no está demostrada.
'''
    for g,a in der.groupby('grupo',sort=False):
        doc+=f'\n### {g.capitalize()} ({len(a)})\n\n| Feature | Fórmula | Insumos | Disponibilidad | Codificación | n | ρ | Prevalencia baja/alta (%) |\n|---|---|---|---|---|---:|---:|---:|\n'
        b=a[['feature','formula','insumos','disponibilidad','codificacion','n','spearman','prevalencia_baja_pct','prevalencia_alta_pct']].copy(); b['spearman']=b.spearman.map(num); b['prevalencia']=b.prevalencia_baja_pct.map(num)+' / '+b.prevalencia_alta_pct.map(num); doc+=rows(b.drop(columns=['prevalencia_baja_pct','prevalencia_alta_pct']))+'\n'
    doc+='\n## Reproducción\n\n`python scripts/07_ingenieria_features.py` (desde la raíz del proyecto). Requiere la salida de 06 y Gold. `notebooks/02_features.ipynb` muestra la evidencia, fórmulas y decisiones. No incluye modelos ni splits.\n'
    (RAIZ/'docs'/'07_ingenieria_features.md').write_text(doc,encoding='utf-8')

if __name__=='__main__': main()
