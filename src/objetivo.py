"""Búsqueda de valoraciones y construcción del objetivo."""
import numpy as np
import pandas as pd


def buscar_futuras(datos, meses, tolerancia_max):
    """Entrada ordenada, única por jugador-fecha; empate: fecha anterior."""
    fechas = datos.VALUATION_DATE.to_numpy(dtype='datetime64[D]')
    metas = (datos.VALUATION_DATE + pd.DateOffset(months=meses)).to_numpy(dtype='datetime64[D]')
    ids = datos.PLAYER_ID.to_numpy()
    valores = datos.MARKET_VALUE_IN_EUR.to_numpy(float)
    n = len(datos)
    idx = np.full(n, -1, dtype=int)
    conteo = np.zeros(n, dtype=int)
    minimo = np.full(n, np.nan)
    cortes = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, n]
    for a, b in zip(cortes[:-1], cortes[1:]):
        t, q = fechas[a:b], metas[a:b]
        inicio = np.arange(1, b-a+1)
        fin = np.searchsorted(t, q, side='right')
        conteo[a:b] = fin-inicio
        pos = np.searchsorted(t, q, side='left')
        mejor = np.full(b-a, np.inf)
        for candidato in (pos-1, pos):
            filas = np.flatnonzero((candidato >= inicio) & (candidato < len(t)))
            c = candidato[filas]
            dist = np.abs((t[c]-q[filas]).astype(int))
            aceptar = (dist <= tolerancia_max) & (dist < mejor[filas])
            f = filas[aceptar]
            idx[a+f] = a+c[aceptar]
            mejor[f] = dist[aceptar]
        for i in np.flatnonzero(conteo[a:b]):
            minimo[a+i] = valores[a+i+1:a+fin[i]].min()
    ok = idx >= 0
    fut_fecha = np.full(n, np.datetime64('NaT'), dtype='datetime64[D]')
    fut_valor = np.full(n, np.nan)
    desv = np.full(n, np.nan)
    fut_fecha[ok] = fechas[idx[ok]]
    fut_valor[ok] = valores[idx[ok]]
    desv[ok] = (fut_fecha[ok]-metas[ok]).astype(int)
    return pd.DataFrame({'FECHA_OBJETIVO':metas,'FUT_FECHA':fut_fecha,
                         'FUT_VALOR_EUR':fut_valor,'DESV_DIAS':desv,
                         'N_VALORACIONES':conteo,'MIN_VALOR_CAMINO_EUR':minimo})


def buscar_ultima_futura(datos, meses, tolerancia):
    """Última valoración estrictamente posterior dentro de [meta-delta, meta+delta]."""
    fechas = datos.VALUATION_DATE.to_numpy(dtype='datetime64[D]')
    metas = (datos.VALUATION_DATE + pd.DateOffset(months=meses)).to_numpy(dtype='datetime64[D]')
    ids = datos.PLAYER_ID.to_numpy()
    valores = datos.MARKET_VALUE_IN_EUR.to_numpy(float)
    n = len(datos)
    idx = np.full(n, -1, dtype=int)
    delta = np.timedelta64(tolerancia, 'D')
    cortes = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, n]
    for a, b in zip(cortes[:-1], cortes[1:]):
        t, q = fechas[a:b], metas[a:b]
        ult = np.searchsorted(t, q + delta, side='right') - 1
        filas = np.flatnonzero((ult > np.arange(b-a)) & (ult >= 0))
        filas = filas[t[ult[filas]] >= q[filas]-delta]
        idx[a+filas] = a+ult[filas]
    ok = idx >= 0
    fut_fecha = np.full(n, np.datetime64('NaT'), dtype='datetime64[D]')
    fut_valor = np.full(n, np.nan)
    desv = np.full(n, np.nan)
    fut_fecha[ok] = fechas[idx[ok]]
    fut_valor[ok] = valores[idx[ok]]
    desv[ok] = (fut_fecha[ok]-metas[ok]).astype(int)
    return pd.DataFrame({'FECHA_OBJETIVO':metas,'FUT_FECHA':fut_fecha,
                         'FUT_VALOR_EUR':fut_valor,'DESV_DIAS':desv})


def estados_ventana(base, futuro, tolerancia, corte):
    """Corte del snapshot inclusive; resultados inmaduros son provisionales."""
    meta = futuro.FECHA_OBJETIVO
    madura = meta + pd.Timedelta(days=tolerancia) <= corte
    candidata = futuro.DESV_DIAS.abs().le(tolerancia)
    termina = base.ULTIMA_VALORACION < meta-pd.Timedelta(days=tolerancia)
    return pd.Series(np.select([~madura & candidata, ~madura, candidata, termina],
        ['inmadura_con_candidata','inmadura_sin_candidata','madura_con_candidata',
         'madura_serie_terminada'], default='madura_hueco'), index=base.index)


def construir_objetivo(base, futuro, tolerancia, umbral, corte, incluir_inmaduras=False):
    """Etiqueta nullable, conservando todos los estados de observabilidad.

    Las cantidades de Gold son euros enteros; no se redondean valores.
    FUT_* y las columnas de estado son metadatos, nunca predictores.
    """
    actual = base.MARKET_VALUE_IN_EUR
    valor = futuro.FUT_VALOR_EUR
    for serie in (actual, valor):
        conocida = serie.dropna()
        if not (np.isfinite(conocida).all() and conocida.ge(0).all()
                and conocida.mod(1).eq(0).all()
                and conocida.le(np.iinfo(np.int64).max // 100 - 1).all()):
            raise ValueError('Se requieren importes no negativos en euros enteros, sin redondear')
    if actual.isna().any():
        raise ValueError('Valor inicial nulo en Gold')
    estados = estados_ventana(base, futuro, tolerancia, corte)
    candidata = futuro.DESV_DIAS.abs().le(tolerancia)
    if (candidata & (valor.isna() | futuro.FUT_FECHA.isna())).any():
        raise ValueError('Candidata incompleta')
    madura = estados.eq('madura_con_candidata')
    elegible = (candidata if incluir_inmaduras else madura) & actual.gt(0)
    target = pd.Series(pd.NA, index=base.index, dtype='Int8')
    target.loc[elegible] = (100 * valor.loc[elegible].astype('int64') <=
                            (100 - umbral) * actual.loc[elegible].astype('int64')).astype('Int8')
    estado = estados.map({'madura_con_candidata':'etiquetada',
                          'madura_serie_terminada':'desconocida_serie_terminada',
                          'madura_hueco':'desconocida_hueco',
                          'inmadura_con_candidata':'inmadura_con_candidata',
                          'inmadura_sin_candidata':'inmadura_sin_candidata'})
    estado = estado.mask(actual.le(0), 'valor_inicial_no_positivo')
    return pd.DataFrame({'ESTADO_VENTANA':estados,
                         'ESTADO_ETIQUETA':estado, 'TARGET':target})
