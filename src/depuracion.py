"""Depuración por reglas de dominio aprobadas; Gold y OBT 05 inmutables."""
import pandas as pd
from .config import GOLD, PROCESADOS, CSVS, OBJETIVO

SALIDA = PROCESADOS / '06_dataset_depurado.csv'


def mascaras(d):
    altura = pd.to_numeric(d.HEIGHT_IN_CM.replace('', None))
    edad = pd.to_numeric(d.EDAD.replace('', None))
    return altura.lt(100), edad.lt(15) | edad.gt(45)


def depurar():
    fuente = PROCESADOS/'05_dataset_base.csv'
    tmp = SALIDA.with_suffix('.tmp')
    excluidas = []
    indices = set()
    total = 0
    poblaciones = ['OBT', 'desarrollo', 'desarrollo_etiquetado']
    acumulados = {p: dict(antes=0, despues=0, positivos_antes=0, positivos_despues=0) for p in poblaciones}
    nulos = None
    for k,d in enumerate(pd.read_csv(fuente, chunksize=50000, low_memory=False)):
        h,a = mascaras(d); excluir = h|a
        e = d.loc[excluir,['PLAYER_ID','VALUATION_DATE','HEIGHT_IN_CM','EDAD']].copy()
        e['altura_invalida'] = h[excluir]; e['edad_fuera_rango'] = a[excluir]; excluidas.append(e)
        dev = d.VALUATION_DATE.ge('2014-01-01') & d.FECHA_MADUREZ.lt('2023-07-01')
        lab = dev & d.ESTADO_ETIQUETA.eq('etiquetada') & d[OBJETIVO].notna()
        y = pd.to_numeric(d[OBJETIVO].where(lab)).eq(1)
        for p,m in zip(poblaciones,[pd.Series(True,index=d.index),dev,lab]):
            r = acumulados[p]; r['antes'] += int(m.sum()); r['despues'] += int((m&~excluir).sum())
            if p == 'desarrollo_etiquetado':
                r['positivos_antes'] += int((m&y).sum()); r['positivos_despues'] += int((m&~excluir&y).sum())
        conteo = d.loc[dev&~excluir].isna().sum()
        nulos = conteo if nulos is None else nulos.add(conteo)
        indices.update(d.index[excluir]); total += len(d)
    # CSV de 05: una fila física por registro. Copiar bytes conserva todas las celdas.
    with fuente.open('rb') as f, tmp.open('wb') as out:
        out.write(next(f)); n = 0
        for i, linea in enumerate(f):
            if i not in indices: out.write(linea)
            n += 1
    if n != total:
        tmp.unlink(); raise ValueError('CSV con filas multilínea: revisar formato de 05')
    tmp.replace(SALIDA)
    e = pd.concat(excluidas, ignore_index=True); e.to_csv(CSVS/'06_filas_excluidas.csv',index=False)
    resumen = []
    for p,r in acumulados.items():
        row = dict(poblacion=p,antes=r['antes'],excluidas=r['antes']-r['despues'],despues=r['despues'])
        if p=='desarrollo_etiquetado': row.update(positivos_antes=r['positivos_antes'],positivos_despues=r['positivos_despues'],prevalencia_despues_pct=100*r['positivos_despues']/r['despues'])
        resumen.append(row)
    pd.DataFrame(resumen).to_csv(CSVS/'06_depuracion_resumen.csv',index=False)
    assert len(e)==resumen[0]['excluidas'] and not e.duplicated(['PLAYER_ID','VALUATION_DATE']).any()
    pd.DataFrame({'columna':nulos.index,'nulos':nulos.values,'n':acumulados['desarrollo']['despues'],'nulos_pct':100*nulos.values/acumulados['desarrollo']['despues']}).to_csv(CSVS/'06_nulos_depurado.csv',index=False)
    ev = pd.read_csv(GOLD/'fact_match_event.csv',usecols=['MINUTE','EVENT_TYPE'])
    m=ev.MINUTE.eq(-1); tabla=ev.groupby('EVENT_TYPE',dropna=False).size().rename('eventos').to_frame(); tabla['minute_menos_1']=ev[m].groupby('EVENT_TYPE',dropna=False).size().reindex(tabla.index,fill_value=0); tabla['pct']=100*tabla.minute_menos_1/tabla.eventos; tabla.loc['TOTAL']=[len(ev),int(m.sum()),100*m.mean()]; tabla.to_csv(CSVS/'06_minute_menos_1.csv')
    # MINUTE no pertenece a OBT ni participa en los agregados de 05.
    print(pd.DataFrame(resumen).to_string(index=False),flush=True)
    return e
