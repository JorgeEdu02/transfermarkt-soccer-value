### Deriva natural y capacidad de revisión

**Observación.** La reproducción histórica (julio de 2023 a junio de 2026) comprende 139.042 solicitudes. Se observa deriva respecto a las 279.306 observaciones del entrenamiento original. Los PSI máximos corresponden al contexto de liga (6,76), contexto de club (4,13) e historial de transferencias (4,00). En 2025Q3, 28 de las 52 variables monitoreadas superan 0,25, utilizado aquí solo como referencia descriptiva.

![PSI de características seleccionadas](figs/psi_natural.png)

**Interpretación.** La proporción de observaciones con transferencias históricas registradas aumenta del 47,32 % en entrenamiento al 99,93 % en 2026Q2. La mediana de jugadores valorados en el contexto de liga pasa de 1.040 a 532 (entre valores conocidos). La auditoría independiente contra Gold no encontró discrepancias en los conteos históricos de transferencias ni en los conteos de club y liga para las 18.588 observaciones muestreadas. Las diferencias son compatibles con cambios de cobertura, composición y actividad del mercado; sus contribuciones respectivas no están identificadas. La auditoría inicial ya constató cobertura deportiva desigual: solo 14 de 31 ligas domésticas tenían apariciones registradas, concentradas en el fútbol europeo. La cobertura no equivale a representatividad del mercado real.

**Capacidad operativa.** La política fija de revisión utiliza el score `p × MARKET_VALUE_IN_EUR` y el umbral de 416.289,57 euros de score. En las 139.042 solicitudes genera 37.136 revisiones (26,71 %), frente a 34.350 (24,70 %) de la heurística: 2.786 revisiones adicionales (+8,11 % relativo). Supera la referencia en 10 de 12 trimestres. En Q1 de 2024, 2025 y 2026, el percentil 90 del valor de mercado aumenta de 7 a 15 y 15 millones de euros, con probabilidades medias cercanas al 18 %. El mayor valor y la menor proporción de mayores de 30 años son explicaciones plausibles del aumento relativo de revisiones, sin demostrar una descomposición causal.

![Tasas de revisión](figs/capacidad_revision.png)

**Desempeño.** Las seis cohortes completamente maduras presentan ROC-AUC entre 0,749 y 0,818, sin una caída monotónica. Sobre las 63.083 etiquetas definitivas disponibles al cierre, la reducción de depreciación no alertada es 84,84 %, pero se generan 16.869 revisiones frente a 13.628 de la heurística (+23,78 % relativo). Por tanto, no se satisface el objetivo conjunto de reducción y capacidad. La reducción se refiere a depreciación histórica no alertada, no a pérdidas reales evitadas. La evaluación reproduce el holdout del PSet3 y no constituye una validación independiente.

![ROC-AUC por cohorte](figs/auc_cohortes.png)

**Decisión.** Conservar las características, el champion y los umbrales iniciales. Monitorear por separado el alejamiento respecto al entrenamiento fijo, los cambios respecto al tráfico estacional reciente, el desempeño sobre etiquetas maduras y la capacidad de revisión. Una alerta de deriva de entradas no debe activar por sí sola el reentrenamiento ni la promoción. Los umbrales de monitoreo y criterios de degradación quedan pendientes de calibración; la referencia reciente no sustituye a la fija.

**Justificación.** La deriva de entradas es real respecto al snapshot de referencia, pero no demuestra por sí misma degradación predictiva. Cambiar los umbrales a partir del holdout ocultaría el incumplimiento observado y comprometería su interpretación.

### Escenarios inducidos

**Observación.** La deriva natural no permite aislar los efectos de cambios de población y de resultados.

**Decisión.** Construir dos escenarios independientes. En el primero, seleccionar el 25 % de las solicitudes reales de 2024Q2 sin reemplazo, con peso diez veces mayor para jugadores mayores de 30 años. En el segundo, mantener las entradas originales y reducir al 50 % las valoraciones futuras conocidas de un subconjunto reproducible (aproximadamente 45 % de los jugadores cuya primera observación de producción tiene edad inferior a 25 años). Recalcular el target a partir de los valores futuros modificados y conservar las fechas de madurez y resultados desconocidos.

**Justificación.** El primer escenario cambia la composición del tráfico sin fabricar características; también cambia el volumen, por lo que conviene compararlo con una muestra aleatoria del mismo tamaño. El segundo genera resultados supervisados sintéticos para probar la detección diferida de cambios en la relación entrada-resultado. No representa una trayectoria de mercado contrafactual completa: las entradas posteriores siguen siendo históricas. Los resultados sintéticos permanecen separados de los reales y cualquier modelo entrenado con ellos tiene carácter experimental. La magnitud de las intervenciones y su efecto sobre las alertas aún deben comprobarse.

Fuentes: `05_psi_exploratorio.csv`, `05_perfil_trimestral.csv`, `05_predicciones_historico.csv` (resumen de la campaña), `05_desempeno_cohortes.csv`, salida de `05_auditar_deriva.py`, evaluación diferida de `05_evaluar_historico.py` y auditoría 01 del PSet3.
