"""Agregaciones retrospectivas de Gold. Sin transformaciones aprendidas.
Las ventanas son [t-W, t), salvo el contexto de valoraciones explícitamente <= t.
"""
from bisect import bisect_left, insort
from collections import deque, defaultdict
import numpy as np
import pandas as pd

BIG = 100_000
ORIGEN = np.datetime64('1900-01-01', 'D')


def dias(x):
    return (np.asarray(x, dtype='datetime64[D]') - ORIGEN).astype('int64')


class Ventanas:
    """Prefijos de suma y conteo no nulo; consulta por clave y fecha.
    Claves no negativas; -1 representa clave ausente. No se publican los conteos válidos.
    """
    def __init__(self, clave, fecha, valores):
        clave = np.asarray(clave, dtype='int64')
        d = dias(fecha)
        assert ((d >= 0) & (d < BIG)).all() and (clave >= 0).all()
        k = clave * BIG + d
        order = np.argsort(k, kind='stable')
        self.k = k[order]
        self.sums = {}
        self.counts = {}
        for c, x in valores.items():
            x = np.asarray(x, dtype=float)[order]
            self.sums[c] = np.r_[0., np.cumsum(np.nan_to_num(x, nan=0.))]
            self.counts[c] = np.r_[0, np.cumsum(~np.isnan(x))]
        self.raw = {c: np.asarray(x, dtype=float)[order] for c,x in valores.items()}

    def limites(self, clave, fecha, ventana=None, lag=0):
        clave = np.asarray(clave, dtype='int64')
        q = clave * BIG + dias(fecha)
        hi = np.searchsorted(self.k, q-lag, side='left')
        lo = np.searchsorted(self.k, clave*BIG if ventana is None else np.maximum(clave*BIG,q-lag-ventana), side='left')
        lo = np.minimum(lo,hi)
        return lo, hi, clave >= 0

    def suma(self, limites, col, conteo=False):
        lo,hi,ok = limites
        v = self.sums[col][hi]-self.sums[col][lo]
        valid = self.counts[col][hi]-self.counts[col][lo]
        return np.where(ok & ((valid>0) | conteo),v,np.nan)

    def maximo(self, limites, col):
        lo,hi,ok = limites
        out = np.full(len(lo),np.nan)
        # Solo ventanas distintas; evita repetir cálculos de club-fecha.
        pairs, inverse = np.unique(np.column_stack([lo,hi]),axis=0,return_inverse=True)
        x = self.raw[col]
        r = np.full(len(pairs),np.nan)
        for j,(a,b) in enumerate(pairs):
            if self.counts[col][b]>self.counts[col][a]:
                r[j] = np.nanmax(x[a:b])
        out[ok] = r[inverse[ok]]
        return out


def ultimo(base, historia, clave, fecha, columnas):
    """Último registro estrictamente anterior; historia única por clave-fecha."""
    q=base[[clave,'VALUATION_DATE']].assign(_i=np.arange(len(base)))
    h=historia[[clave,fecha]+columnas].dropna(subset=[clave,fecha])
    assert not h.duplicated([clave,fecha]).any()
    r=pd.merge_asof(q.sort_values('VALUATION_DATE'),h.sort_values(fecha),by=clave,
        left_on='VALUATION_DATE',right_on=fecha,allow_exact_matches=False)
    return r.sort_values('_i').reset_index(drop=True)[[fecha]+columnas]


def contexto_valoraciones(v, ventana=365):
    """Una última valoración por jugador, t incluido, edad <= ventana.
    Excluye al propio jugador. Actualiza club y liga al cambiar su última valoración.
    Retorna estadísticas alineadas con v, que tiene clave jugador-fecha única.
    """
    v=v.reset_index(drop=True)
    club=pd.factorize(v.CLUB_ID)[0]; liga=pd.factorize(v.COMPETITION_ID)[0]
    d=dias(v.VALUATION_DATE); p=v.PLAYER_ID.to_numpy(); val=v.MARKET_VALUE_IN_EUR.to_numpy(float)
    order=np.argsort(d,kind='stable'); dates=d[order]
    splits=np.r_[0,np.flatnonzero(np.diff(dates))+1,len(order)]
    out=np.full((len(v),6),np.nan)
    active={}; expiry=deque(); lists=[defaultdict(list),defaultdict(list)]; sums=[defaultdict(float),defaultdict(float)]
    def remove(j):
        for k,g in enumerate((club[j],liga[j])):
            if g>=0:
                a=lists[k][g]; a.pop(bisect_left(a,val[j])); sums[k][g]-=val[j]
    for l,r in zip(splits[:-1],splits[1:]):
        day=dates[l]; rows=order[l:r]
        while expiry and d[expiry[0]]<day-ventana:
            j=expiry.popleft()
            if active.get(p[j])==j:
                remove(j); del active[p[j]]
        for j in rows:
            if p[j] in active: remove(active[p[j]])
            active[p[j]]=j; expiry.append(j)
            for k,g in enumerate((club[j],liga[j])):
                if g>=0:
                    insort(lists[k][g],val[j]); sums[k][g]+=val[j]
        for j in rows:
            for k,g in enumerate((club[j],liga[j])):
                if g<0: continue
                a=lists[k][g]; n=len(a)-1; out[j,k*3+2]=n
                if n:
                    pos=bisect_left(a,val[j]); x=(n-1)//2; y=n//2
                    out[j,k*3]=(sums[k][g]-val[j])/n
                    out[j,k*3+1]=(a[x+(x>=pos)]+a[y+(y>=pos)])/2
    return pd.DataFrame(out,columns=['CLUB_VALOR_MEDIO_EUR','CLUB_VALOR_MEDIANO_EUR','CLUB_N_JUGADORES_VALORADOS',
                                    'LIGA_VALOR_MEDIO_EUR','LIGA_VALOR_MEDIANO_EUR','LIGA_N_JUGADORES_VALORADOS'])
