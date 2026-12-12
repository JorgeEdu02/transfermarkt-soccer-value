"""Reporte 08 desde la evidencia y el manifiesto aprobado."""
import pandas as pd
from src.config import RAIZ, CSVS
from src.seleccion import columnas_pipeline


def main():
    s=pd.read_csv(CSVS/'08_resumen.csv').iloc[0]
    f=pd.read_csv(CSVS/'08_features_seleccionadas.csv')
    r=pd.read_csv(CSVS/'08_redundancias_aprobadas.csv')
    a=pd.read_csv(CSVS/'08_clasificacion_recalculada.csv')
    strict=a[a.grupo_revision.ne('condicionada')]
    counts=strict.groupby('grupo_calculado').size().to_dict()
    tr=pd.read_csv(CSVS/'07_transformaciones.csv').iloc[0]
    text=f'''# 08 — Selección de características

Entrada: `07_dataset_features.csv`. Salida: `08_dataset_modelo.csv` ({int(s.filas):,} filas × {int(s.columnas)} columnas): {int(s.principales)} predictores principales, {int(s.opcionales)} opcionales y {int(s.metadatos_y_baseline)} campos auxiliares. Se conservan las {int(s.etiquetas_disponibles):,} etiquetas disponibles, incluidas provisionales, y las filas sin etiqueta. No se asignan particiones ni se eliminan filas. Gold y 07 permanecen intactos.

## Cálculo, evidencia, interpretación y decisión

Pearson y Spearman por pares válidos; V de Cramér corregido por sesgo para nominales; cobertura, cardinalidad, jugadores representados, ceros, cobertura anual y prevalencia con/sin dato. Cohorte: {int(s.desarrollo_etiquetado):,} observaciones maduras etiquetadas desde 2014-01-01 con `FECHA_MADUREZ < 2023-07-01` ({int(s.positivos):,} positivas, {int(s.jugadores_desarrollo):,} jugadores). No se usa el target del periodo reservado para elegir features. Cobertura del histórico completo de salida: solo estructural.

| Qué calculamos | Qué obtuvimos | Qué implica | Decisión aprobada |
|---|---|---|---|
| Asociación ≥0,10 y cobertura ≥80% | G1: {counts.get('G1',0)} | Señal marginal y datos disponibles | Conservar salvo redundancias aprobadas; país de nacimiento y competición incluidos. |
| Asociación ≥0,10 y cobertura <80% | G2: {counts.get('G2',0)} | Señal con información incompleta | abs(Spearman)>0,20 y cobertura ≥70%; tras redundancias quedan 4 opcionales. |
| Asociación débil/indeterminada y cobertura <80% | G3: {counts.get('G3',0)} | Menor evidencia marginal | Excluir salvo goles 180/365D por explicabilidad; imputar 0. |
| Asociación débil/indeterminada y cobertura ≥80% | G4: {counts.get('G4',0)} | Disponibilidad pero señal débil | Seis excepciones aprobadas: contexto de club/liga y sustituciones por lesión. |
| Disponibilidad histórica no certificada | {len(a)-len(strict)} condicionadas | Riesgo de usar snapshot futuro | Excluir. País de nacimiento se admite como atributo estable; competición es la registrada en la valoración. |
| Valor original vs log1p | Asimetría {tr.asimetria_original:.2f} → {tr.asimetria_log:.2f} | Preserva el orden, comprime extremos válidos | Conservar log1p de valores y log-retornos; no duplicarlos. Edad y edad² se mantienen para modelos lineales. |
| Redundancias | {len(r)} retiradas de X | Coincidencias exactas en desarrollo o asociaciones altas | Eliminar según acuerdos, no automáticamente por correlación. |

La asociación marginal no demuestra utilidad incremental. Los umbrales son criterios de cribado, no significancia estadística. El manifiesto congelado prevalece sobre una eventual reclasificación en otro snapshot.

## Lista completa de predictores

Cobertura y asociación antes de imputar. V = V de Cramér. Se mantienen los NULL en la salida de 08; los tratamientos se aplicarán en 09.
'''
    for g in ['G1','G2','G3','G4']:
        part=f[f.grupo_revision.eq(g)]
        text+=f'\n### {g} ({len(part)})\n\n| Feature | Asociación | Cobertura | Grupo pipeline | Tratamiento | Tag |\n|---|---:|---:|---|---|---|\n'
        for row in part.itertuples():
            assoc=f'{row.v_cramer:.4f} (V)' if pd.notna(row.v_cramer) else f'{row.spearman:+.4f}'
            text+=f'| `{row.feature}` | {assoc} | {row.cobertura_pct:.2f}% | {row.tipo_pipeline} | {row.tratamiento_nulos} | {row.tag_experimento} |\n'
    text+='''
## Redundancias aprobadas

| Retirada de X | Referencia | Spearman | Igualdad desarrollo | Igualdad histórico | Motivo |
|---|---|---:|---:|---:|---|
'''
    for row in r.itertuples():
        text+=f'| `{row.eliminada_de_X}` | `{row.referencia}` | {row.spearman:.6f} | {row.igualdad_desarrollo_pct:.2f}% | {row.igualdad_total_pct:.2f}% | {row.motivo} |\n'
    text+='''
Las 14 duplicidades exactas de desarrollo mantienen igualdad del 100% en este histórico completo. La igualdad incluye NULL/NULL; Spearman usa pares conocidos. No implica equivalencia semántica en snapshots futuros. `MARKET_VALUE_IN_EUR` se retira de X pero se conserva para métricas económicas. Los conteos de capitanía apuntan a titularidad válida, que también se retira. Los horizontes históricos, clubes de destino y transferencias, drawdown y meses desde pico se mantienen cuando fueron aprobados: describen fenómenos distintos.

## Contrato para etapa 09 (sin fit en 08)

| Grupo | CORE | CORE + G2 | Tratamiento en 09 |
|---|---:|---:|---|
'''
    treatments={'numericas_completas':'Sin nulos en el snapshot; escalar según familia, fit solo train; revisar nulos inesperados.', 'numericas_mediana':'Mediana train + indicador isna antes de imputar; escalado según familia.', 'numericas_cero':'SimpleImputer(strategy="constant", fill_value=0); escalado según familia.', 'categoricas':'SimpleImputer(strategy="constant", fill_value="DESCONOCIDO") + OneHotEncoder(handle_unknown="ignore"), fit solo train.', 'ya_listas':'Binarias, passthrough.'}
    for k,cols in columnas_pipeline().items():
        text+=f'| `{k}` | {len(cols)} | {len(columnas_pipeline(True)[k])} | {treatments[k]} |\n'
    text+='''
Activar G2 **antes** de construir el ColumnTransformer. Las cuatro columnas conservan sus nulos y el tag `G2_OPCIONAL`; desactivar el grupo excluye también sus indicadores de ausencia. Comparar CORE y CORE+G2 con las mismas filas, CV temporal, modelo e hiperparámetros. Registrar `feature_set=CORE` o `CORE_G2` en MLflow. No usar test para elegir.

Obtener indicadores antes de imputar (por ejemplo `MissingIndicator(features="all")` para estabilidad por fold). Son 11 en CORE y 15 con G2 antes de una posible reducción de máscaras redundantes. Medianas por feature pueden crear combinaciones de retornos y valores no coherentes; son sustitutos estadísticos, no valoraciones observadas. No imputar objetivo. Goles: 0 imputado significa cero goles registrados, no necesariamente reales; preservar TIENE_PARTIDOS_180D/365D. Racha: 0 indica ausencia de racha observable cuando falta el dato. País/competición: desconocido, no moda. No se aprende ninguna mediana, escalado ni vocabulario en 08.

### Simulación de constantes (no modifica la salida)

| Feature | Cobertura original | Spearman original | Spearman con cero | Cobertura simulada |
|---|---:|---:|---:|---:|
'''
    for row in f[f.tipo_pipeline.eq('numericas_cero')].itertuples():
        text+=f'| `{row.feature}` | {row.cobertura_pct:.2f}% | {row.spearman:+.4f} | {row.spearman_tras_cero:+.4f} | 100% |\n'
    text+='''
## Reproducción

```python
from src.seleccion import columnas_X, columnas_pipeline, indicadores_ausencia
INCLUIR_G2 = False
X = datos[columnas_X(INCLUIR_G2)]
grupos = columnas_pipeline(INCLUIR_G2)
# ajustar el pipeline exclusivamente en train en etapa 09
```

- `docs/08_decisiones_columnas.csv`: manifiesto congelado de las 243 columnas, roles, tags, tratamientos y motivos.
- `outputs/csvs/08_diccionario_seleccion.csv`: manifiesto con evidencia recalculada; `08_features_seleccionadas.csv`: 53 candidatas; `08_clasificacion_recalculada.csv`: 214 evaluadas; `08_redundancias_aprobadas.csv`: 28 pares. Los CSV de propuesta conservan las revisiones históricas.
- `src/seleccion.py`: listas explícitas y funciones. `METADATOS` y `SOLO_BASELINE` nunca entran a X. Los dos campos MINUTOS_180D y MINUTOS_180D_ANTERIORES se retienen exclusivamente para la heurística de negocio; fechas, madurez, estados, target y valor futuro solo para auditoría/validación.
- `python scripts/08_seleccion_features.py` desde la raíz después de 07. El dataset conserva los nulos, incluso los de imputación constante, para aplicar idéntica preparación en entrenamiento e inferencia en 09. No hay modelos, particiones ni imputación efectiva todavía.
'''
    (RAIZ/'docs'/'08_seleccion_features.md').write_text(text,encoding='utf-8')
