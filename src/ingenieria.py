"""07: transformaciones deterministas, exclusivamente información disponible hasta t.
No fit, imputación, selección ni lectura de etiquetas para construir X.
"""
import numpy as np
import pandas as pd
from .features import Ventanas
from .config import GOLD

KEY = ['PLAYER_ID','VALUATION_DATE']
CAT = ['FOOT','POSITION','SUB_POSITION','COUNTRY_OF_CITIZENSHIP','COUNTRY_OF_BIRTH','PAIS_COMPETICION','TIPO_COMPETICION','SUBTIPO_COMPETICION','CONFEDERACION','COMPETITION_ID']


def ratio(a,b):
    return a / b.where(b.gt(0))


def logpos(a):
    return np.log(a.where(a.gt(0)))


def log1p(a):
    return np.log1p(a.where(a.ge(0)))


def binary(a,b):
    return a.ne(b).astype(float).where(a.notna() & b.notna())


def dias_desde(t,s):
    r=(t-pd.to_datetime(s)).dt.days
    assert r.dropna().ge(0).all()
    return r


def historia(v):
    v=v.sort_values(KEY).reset_index(drop=True)
    assert not v.duplicated(KEY).any()
    g=v.groupby('PLAYER_ID',sort=False)
    ret=logpos(v.MARKET_VALUE_IN_EUR)-logpos(g.MARKET_VALUE_IN_EUR.shift())
    vol=ret.groupby(v.PLAYER_ID).rolling(4,min_periods=2).std().reset_index(level=0,drop=True).reindex(v.index)
    sign=np.sign(ret).fillna(0)
    run=(sign.ne(sign.shift())|v.PLAYER_ID.ne(v.PLAYER_ID.shift())).cumsum()
    streak=(sign*(sign.groupby(run).cumcount()+1)).where(ret.notna())
    return v[KEY].assign(VOLATILIDAD_4_RET=vol,RACHA_VALOR=streak)


def fuentes(base):
    """Denominadores de tasas sobre exactamente los mismos registros; Gold <t."""
    p=pd.read_csv(GOLD/'fact_player_match.csv',usecols=['PLAYER_ID','GAME_DATE','GAME_ID','CLUB_ID','COMPETITION_ID','IS_WIN','IS_STARTER','IS_CAPTAIN','MINUTES_PLAYED','GOALS','ASSISTS','YELLOW_CARDS','RED_CARDS'],parse_dates=['GAME_DATE'])
    v=pd.read_csv(GOLD/'fact_player_valuation.csv',usecols=KEY+['MARKET_VALUE_IN_EUR'],parse_dates=['VALUATION_DATE'])
    h=base.merge(historia(v),on=KEY,how='left',validate='one_to_one').drop(columns=KEY)
    k=base.PLAYER_ID; t=base.VALUATION_DATE
    metrics={}
    for c in ['MINUTES_PLAYED','GOALS','ASSISTS','IS_STARTER','IS_CAPTAIN','YELLOW_CARDS','RED_CARDS']:
        metrics['valid_'+c]=p[c].notna().astype(int)
    for c in ['GOALS','ASSISTS','YELLOW_CARDS','RED_CARDS']:
        ok=p[c].notna() & p.MINUTES_PLAYED.notna()
        metrics[c]=p[c].where(ok); metrics['min_'+c]=p.MINUTES_PLAYED.where(ok)
    ok=p.GOALS.notna()&p.ASSISTS.notna()&p.MINUTES_PLAYED.notna()
    metrics['GA']=(p.GOALS+p.ASSISTS).where(ok); metrics['min_GA']=p.MINUTES_PLAYED.where(ok)
    z=Ventanas(p.PLAYER_ID,p.GAME_DATE,metrics)
    for w in [180,365]:
        b=z.limites(k,t,w)
        for c in metrics:
            h[f'{c}_{w}D']=z.suma(b,c,c.startswith('valid_'))
    del z,metrics
    games=p.drop_duplicates(['GAME_ID','CLUB_ID']); z=Ventanas(games.CLUB_ID,games.GAME_DATE,{'valid_win':games.IS_WIN.notna().astype(int)})
    h['valid_win_club']=z.suma(z.limites(base.CLUB_ID,t,365),'valid_win',True)
    del z,games
    games=p[['GAME_ID','GAME_DATE','COMPETITION_ID']].dropna().drop_duplicates(['GAME_ID','COMPETITION_ID'])
    codes=pd.factorize(pd.concat([games.COMPETITION_ID,base.COMPETITION_ID],ignore_index=True))[0]
    z=Ventanas(codes[:len(games)],games.GAME_DATE,{'n':np.ones(len(games))})
    h['LIGA_PARTIDOS_REGISTRADOS_365D']=z.suma(z.limites(codes[len(games):],t,365),'n',True)
    h['LIGA_CUBIERTA_DIM']=base.COMPETITION_ID.isin(pd.read_csv(GOLD/'dim_competition.csv',usecols=['COMPETITION_ID']).COMPETITION_ID).astype(int)
    h['CLUB_CUBIERTO_DIM']=base.CLUB_ID.isin(pd.read_csv(GOLD/'dim_club.csv',usecols=['CLUB_ID']).CLUB_ID).astype(int)
    return h


def derivar(d,h):
    out={}; catalog=[]
    def add(n,x,g,f,src,why,enc='numérica continua'):
        assert n not in out and n not in d
        out[n]=x
        catalog.append(dict(feature=n,grupo=g,formula=f,insumos=src,disponibilidad='En t: '+why,codificacion=enc))
    def flag(n,x,g,f,src,why): add(n,x,g,f,src,why,'binaria 0/1; NULL si indeterminada')
    V=d.MARKET_VALUE_IN_EUR; t=pd.to_datetime(d.VALUATION_DATE)
    hist='valoraciones observadas hasta t; los rezagos son estrictamente anteriores'
    dep='apariciones con GAME_DATE < t, dentro de la ventana indicada'
    ctx='contexto de valoraciones hasta t, última por jugador de hasta 365 días, excluye jugador evaluado'
    tr='transferencias con TRANSFER_DATE < t; no se usan como objetivo'
    for lab,col in [('ULTIMA','VALOR_ANTERIOR_EUR')]+[(f'{m}M',f'VALOR_PREVIO_{m}M_EUR') for m in [6,12,18]]:
        add('RET_'+lab,ratio(V,d[col])-1,'historial',f'V / {col} - 1',f'MARKET_VALUE_IN_EUR; {col}',hist)
        add('LOG_RET_'+lab,logpos(V)-logpos(d[col]),'historial',f'ln(V) - ln({col})',f'MARKET_VALUE_IN_EUR; {col}',hist)
    add('DRAWDOWN',1-ratio(V,d.VALOR_PICO_HISTORICO_EUR),'historial','1 - V / pico','MARKET_VALUE_IN_EUR; VALOR_PICO_HISTORICO_EUR',hist)
    for n,c,div in [('DIAS_DESDE_VALOR_ANTERIOR','FECHA_VALOR_ANTERIOR',1),('MESES_DESDE_PICO','FECHA_PICO_HISTORICO',30.4375),('MESES_SIN_CAMBIO','FECHA_ULT_CAMBIO_VALOR',30.4375),('ANIOS_EN_SERIE','FECHA_PRIMERA_VALORACION',365.2425)]:
        add(n,dias_desde(t,d[c])/div,'historial',f'(t - {c}) / {div}',c,hist)
    for n,f in [('VOLATILIDAD_4_RET','desviación muestral de hasta 4 log-retornos consecutivos, mínimo 2 válidos'),('RACHA_VALOR','número firmado de cambios consecutivos del mismo signo; cero si sin cambio; NULL si retorno desconocido')]: add(n,h[n],'historial',f,'fact_player_valuation',hist)
    flag('CAMBIO_CLUB',binary(d.CLUB_ID,d.CLUB_ID_ANTERIOR),'historial','club actual != club anterior','CLUB_ID; CLUB_ID_ANTERIOR',hist)
    add('EDAD_CUADRADA',d.EDAD**2,'perfil','EDAD²','EDAD','edad calculada en t a partir de fecha de nacimiento')
    for pos in ['Goalkeeper','Defender','Midfield','Attack']:
        add('EDAD_X_'+pos.upper(),d.EDAD*d.POSITION.eq(pos).where(d.POSITION.isin(['Goalkeeper','Defender','Midfield','Attack']),np.nan),'perfil',f'EDAD * 1[POSITION={pos}]','EDAD; POSITION','posición del snapshot (no historizada), edad en t; taxonomía fija')
    # Comparación descriptiva, no implica nacionalidad única ni estatus migratorio.
    flag('PAIS_NACIMIENTO_DISTINTO',binary(d.COUNTRY_OF_BIRTH,d.COUNTRY_OF_CITIZENSHIP),'perfil','país nacimiento != ciudadanía registrada','COUNTRY_OF_BIRTH; COUNTRY_OF_CITIZENSHIP','atributos del snapshot; ciudadanía no historizada')
    flag('CIUDADANIA_DISTINTA_LIGA',binary(d.COUNTRY_OF_CITIZENSHIP,d.PAIS_COMPETICION),'perfil','ciudadanía registrada != país liga','COUNTRY_OF_CITIZENSHIP; PAIS_COMPETICION','liga de la valoración; ciudadanía del snapshot no historizada')
    for col in ['MARKET_VALUE_IN_EUR','VALOR_PICO_HISTORICO_EUR','VALOR_ANTERIOR_EUR']+[f'VALOR_PREVIO_{m}M_EUR' for m in [6,12,18]]+['CLUB_VALOR_MEDIO_EUR','CLUB_VALOR_MEDIANO_EUR','LIGA_VALOR_MEDIO_EUR','LIGA_VALOR_MEDIANO_EUR','ULT_TRANSFER_FEE','ULT_TRANSFER_VALOR_EUR','MAX_TRANSFER_FEE_HIST','SUM_TRANSFER_FEE_HIST','SUM_TRANSFER_FEE_730D','CLUB_GASTO_CONOCIDO_365D','CLUB_INGRESO_CONOCIDO_365D','CLUB_MAX_GASTO_365D','CLUB_MAX_INGRESO_365D']:
        g='contexto' if col.startswith(('CLUB_','LIGA_')) else 'transferencias' if 'TRANSFER' in col else 'historial'
        why=tr if 'TRANSFER' in col or col.startswith(('CLUB_GASTO','CLUB_INGRESO','CLUB_MAX')) else ctx if g=='contexto' else hist
        add('LOG_'+col,log1p(d[col]),g,f'ln(1+{col})',col,why)
    for c in ['CLUB','LIGA']:
        for stat in ['MEDIO','MEDIANO']:
            col=f'{c}_VALOR_{stat}_EUR'; add(f'VALOR_REL_{c}_{stat}',ratio(V,d[col]),'contexto',f'V / {col}',f'MARKET_VALUE_IN_EUR; {col}',ctx)
    for w in [180,365]:
        for n,c,prior in [('MINUTOS',f'MINUTOS_{w}D',f'MINUTOS_{w}D_ANTERIORES'),('PARTIDOS',f'PARTIDOS_JUGADOS_{w}D',f'PARTIDOS_{w}D_ANTERIORES')]:
            add(f'DELTA_{n}_{w}D',d[c]-d[prior],'deporte',f'{c} - {prior}',f'{c}; {prior}',dep)
            add(f'VAR_{n}_{w}D',ratio(d[c],d[prior])-1,'deporte',f'{c} / {prior} - 1',f'{c}; {prior}',dep)
        for raw,name in [('MINUTES_PLAYED','MINUTOS'),('GOALS','GOLES'),('ASSISTS','ASISTENCIAS'),('IS_STARTER','TITULARIDAD'),('IS_CAPTAIN','CAPITANIA'),('YELLOW_CARDS','AMARILLAS'),('RED_CARDS','ROJAS')]:
            add(f'N_{name}_VALIDOS_{w}D',h[f'valid_{raw}_{w}D'],'cobertura',f'conteo {raw} no nulo','fact_player_match',dep,'conteo numérico')
        for n,col,den in [('TITULAR_PCT','TITULARIDADES','IS_STARTER'),('CAPITAN_PCT','CAPITANIAS','IS_CAPTAIN'),('MIN_POR_REGISTRO','MINUTOS','MINUTES_PLAYED')]:
            add(f'{n}_{w}D',ratio(d[f'{col}_{w}D'],h[f'valid_{den}_{w}D']),'deporte',f'{col}_{w}D / n {den} válido',f'{col}_{w}D; fact_player_match',dep)
        for c,n in [('GOALS','GOLES'),('ASSISTS','ASISTENCIAS'),('GA','GA'),('YELLOW_CARDS','AMARILLAS'),('RED_CARDS','ROJAS')]:
            mins=h[f'min_{c}_{w}D']; x=ratio(90*h[f'{c}_{w}D'],mins).where(mins.ge(270))
            add(f'{n}_POR_90_{w}D',x,'deporte',f'90 * suma {c} / minutos en mismos registros; mínimo 270 minutos','fact_player_match',dep)
    for n,c in [('DIAS_DESDE_ULT_PARTIDO','FECHA_ULT_PARTIDO'),('DIAS_DESDE_PRIMER_PARTIDO','FECHA_PRIMER_PARTIDO'),('DIAS_DESDE_ULT_SUST_LESION','FECHA_ULT_SUST_LESION'),('DIAS_DESDE_ULT_TRANSFER','FECHA_ULT_TRANSFER')]:
        add(n,dias_desde(t,d[c]),'transferencias' if 'TRANSFER' in n else 'deporte',f't - {c}',c,tr if 'TRANSFER' in n else 'eventos o partidos estrictamente anteriores a t')
    add('TASA_VICTORIAS_CLUB_365D',ratio(d.CLUB_VICTORIAS_365D,h.valid_win_club),'contexto','victorias / partidos del club con resultado conocido','CLUB_VICTORIAS_365D; fact_player_match',dep)
    add('PARTICIPACION_MIN_CLUB_365D',ratio(d.MINUTOS_CON_CLUB_ACTUAL_365D,90*d.CLUB_PARTIDOS_365D),'contexto','minutos con club / (90 * partidos registrados del club); aproximación, puede superar 1','MINUTOS_CON_CLUB_ACTUAL_365D; CLUB_PARTIDOS_365D',dep)
    add('FRACCION_SUST_LESION_365D',ratio(d.SUST_LESION_365D,d.N_SUST_MOTIVO_CONOCIDO_365D),'deporte','sustituciones por lesión / salidas con motivo conocido','SUST_LESION_365D; N_SUST_MOTIVO_CONOCIDO_365D','eventos de sustitución anteriores a t; no historial médico')
    flag('ULT_TRANSFER_SIN_COSTO',d.ULT_TRANSFER_FEE.eq(0).astype(float).where(d.ULT_TRANSFER_FEE.notna()),'transferencias','1[fee=0]','ULT_TRANSFER_FEE',tr)
    add('ULT_TRANSFER_FEE_SOBRE_VALOR',ratio(d.ULT_TRANSFER_FEE,d.ULT_TRANSFER_VALOR_EUR),'transferencias','fee / valor asociado a transferencia','ULT_TRANSFER_FEE; ULT_TRANSFER_VALOR_EUR',tr)
    add('VALOR_ACTUAL_SOBRE_ULT_FEE',ratio(V,d.ULT_TRANSFER_FEE).where(d.CLUB_ID.eq(d.ULT_TRANSFER_TO_CLUB_ID)),'transferencias','V / fee; solo si destino último = club actual; no garantiza coste de adquisición','MARKET_VALUE_IN_EUR; ULT_TRANSFER_FEE; CLUB_ID; ULT_TRANSFER_TO_CLUB_ID',tr)
    add('BALANCE_TRANSFER_CLUB_365D',d.CLUB_INGRESO_CONOCIDO_365D-d.CLUB_GASTO_CONOCIDO_365D,'contexto','ingreso conocido - gasto conocido; ambos disponibles','CLUB_INGRESO_CONOCIDO_365D; CLUB_GASTO_CONOCIDO_365D',tr)
    for w in [180,365]:
        for n,c,kind in [('HIST_VALOR',f'N_VALORACIONES_{w}D','count'),('PARTIDOS',f'PARTIDOS_REGISTRADOS_{w}D','count'),('MINUTOS',f'MINUTOS_{w}D','known')]:
            flag(f'TIENE_{n}_{w}D',(d[c].gt(0) if kind=='count' else d[c].notna()).astype(int),'cobertura',f'{c} > 0' if kind=='count' else f'{c} no nulo',c,hist if n=='HIST_VALOR' else dep)
    for n,c in [('EVENTOS_365D','N_EVENTOS_365D'),('TRANSFER_HIST','N_TRANSFER_HIST')]: flag('TIENE_'+n,d[c].gt(0).astype(int),'cobertura',f'{c} > 0',c,'conteo de registros estrictamente anteriores a t')
    for n in ['LIGA_PARTIDOS_REGISTRADOS_365D','LIGA_CUBIERTA_DIM','CLUB_CUBIERTO_DIM']:
        add(n,h[n],'cobertura','conteo de partidos distintos de liga en [t-365,t)' if n.startswith('LIGA_PARTIDOS') else 'identificador presente en dimensión del snapshot','fact_player_match' if n.startswith('LIGA_PARTIDOS') else 'dim_competition / dim_club','partidos anteriores a t' if n.startswith('LIGA_PARTIDOS') else 'dimensión snapshot; disponibilidad histórica no garantizada','conteo numérico' if n.startswith('LIGA_PARTIDOS') else 'binaria 0/1')
    for fn,name in [(np.sin,'SEN'),(np.cos,'COS')]: add('MES_'+name,fn(2*np.pi*(d.MES_VALORACION-1)/12),'calendario',f'{name}(2π(mes−1)/12)','MES_VALORACION','fecha de valoración conocida en t','codificación cíclica determinista')
    r=pd.DataFrame(out,index=d.index)
    assert not np.isinf(r.to_numpy(float)).any()
    return r,pd.DataFrame(catalog)
