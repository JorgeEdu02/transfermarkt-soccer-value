"""EDA descriptiva de la OBT; no modifica datos ni selecciona predictores."""
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .config import RAIZ, PROCESADOS, CSVS, FIGS, OBJETIVO, GOLD
from .depuracion import depurar, SALIDA

INICIO = pd.Timestamp('2014-01-01')
CORTE = pd.Timestamp('2023-07-01')
KEY = ['PLAYER_ID', 'VALUATION_DATE']
AUDITORIA = {'PLAYER_ID','VALUATION_DATE','VALUATION_DATE_KEY','FECHA_OBJETIVO','FUT_FECHA','FUT_VALOR_EUR','FUT_DESV_DIAS','FECHA_MADUREZ','ESTADO_VENTANA','ESTADO_ETIQUETA',OBJETIVO}
IDS = {'CLUB_ID','CLUB_ID_ANTERIOR','ULT_TRANSFER_FROM_CLUB_ID','ULT_TRANSFER_TO_CLUB_ID'}
CAL = {'MES_VALORACION','ANIO_VALORACION'}
AZUL, NARANJA = '#376d91', '#c47740'


def guardar(d, nombre, index=False):
    d.to_csv(CSVS / f'06_{nombre}.csv', index=index)
    return d


def figura(fig, nombre):
    fig.tight_layout(); fig.savefig(FIGS / f'06_{nombre}.png', dpi=140, bbox_inches='tight'); plt.close(fig)


def cargar():
    CSVS.mkdir(parents=True, exist_ok=True); FIGS.mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(RAIZ/'docs/05_catalogo_columnas.csv').set_index('columna')
    fechas = [c for c in cat.index if c.startswith('FECHA_') or c in ('VALUATION_DATE','DATE_OF_BIRTH','FUT_FECHA')]
    d = pd.read_csv(PROCESADOS/'05_dataset_base.csv', parse_dates=fechas, low_memory=False)
    assert set(d.columns)==set(cat.index) and not d.duplicated(KEY).any() and not d[KEY].isna().any().any()
    assert d.MARKET_VALUE_IN_EUR.gt(0).all()
    roles = {c: ('auditoria' if c in AUDITORIA else 'identificador' if c in IDS else 'calendario' if c in CAL else 'fecha_auxiliar' if c in fechas else 'numerica' if pd.api.types.is_numeric_dtype(d[c]) else 'categorica') for c in d}
    num = [c for c in d if roles[c]=='numerica']; cats = [c for c in d if roles[c] in ('categorica','calendario','identificador')]
    # Igual cohorte temporal que 04: incluso las etiquetas ausentes tienen ventana cerrada antes del corte.
    dev = d.loc[d.VALUATION_DATE.ge(INICIO)&d.FECHA_MADUREZ.lt(CORTE)].copy()
    lab = dev.loc[dev.ESTADO_ETIQUETA.eq('etiquetada') & dev[OBJETIVO].notna()].copy()
    assert set(lab[OBJETIVO].unique()) <= {0,1} and lab.FECHA_MADUREZ.lt(CORTE).all()
    resumen = pd.DataFrame([{'poblacion':n,'filas':len(x),'columnas':x.shape[1],'jugadores':x.PLAYER_ID.nunique(),'inicio':x.VALUATION_DATE.min(),'fin':x.VALUATION_DATE.max()} for n,x in [('OBT',d),('desarrollo',dev),('desarrollo_etiquetado',lab)]])
    guardar(resumen,'poblaciones')
    perfil=[]
    for c in d:
        perfil.append(dict(columna=c,bloque=cat.loc[c,'bloque'],rol=roles[c],dtype=str(d[c].dtype),n=len(d),nulos=int(d[c].isna().sum()),nulos_pct=100*d[c].isna().mean(),cardinalidad=d[c].nunique() if c not in AUDITORIA else np.nan,nulos_dev=int(dev[c].isna().sum()),nulos_dev_pct=100*dev[c].isna().mean(),cardinalidad_dev=dev[c].nunique()))
    guardar(pd.DataFrame(perfil),'perfil_columnas')
    print(resumen.to_string(index=False),flush=True)
    return dev,lab,num,cats,cat


def descriptivos(dev,lab,num,cats,cat):
    des=dev[num].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).T
    des['asimetria']=dev[num].skew(); des['ceros']=dev[num].eq(0).sum(); des['nulos']=dev[num].isna().sum()
    guardar(des,'descriptivos',True)
    catstats=[]
    for c in cats:
        vc=dev[c].value_counts(dropna=False); catstats.append(dict(columna=c,cardinalidad=dev[c].nunique(),moda=vc.index[0],frecuencia_moda=int(vc.iloc[0]),nulos=int(dev[c].isna().sum())))
    guardar(pd.DataFrame(catstats),'descriptivos_categoricas')
    filas=[]
    # No duplicar DataFrames completos dentro del bucle.
    groups=[('desarrollo',dev),('clase_0',lab.loc[lab[OBJETIVO].eq(0)]),('clase_1',lab.loc[lab[OBJETIVO].eq(1)])]
    for n,g in groups:
        for c,v in g.isna().sum().items(): filas.append(dict(poblacion=n,columna=c,n=len(g),nulos=v,nulos_pct=100*v/len(g)))
    guardar(pd.DataFrame(filas),'nulos')
    y=lab[OBJETIVO]; obj=pd.DataFrame([dict(clase=int(k),n=v,pct=100*v/len(y)) for k,v in y.value_counts().sort_index().items()]); guardar(obj,'objetivo')
    fig,ax=plt.subplots(figsize=(5,3.5)); ax.bar(['0: no cae ≥30%','1: cae ≥30%'],obj.n,color=[AZUL,NARANJA]); ax.bar_label(ax.containers[0],labels=[f'{v:,.0f} ({p:.1f}%)' for v,p in zip(obj.n,obj.pct)]); ax.set_ylim(0,obj.n.max()*1.16); ax.set_ylabel('Observaciones'); figura(fig,'distribucion_objetivo')
    return des,obj


def atipicos(dev,num):
    filas=[]
    for c in num:
        x=dev[c].dropna(); n=len(x)
        if not n:
            filas.append(dict(columna=c,n=0,iqr_cero=False,sd_cero=False)); continue
        q1,q3=x.quantile([.25,.75]); iqr=q3-q1; lo=q1-1.5*iqr; hi=q3+1.5*iqr; sd=x.std(ddof=0)
        a=x.lt(lo)|x.gt(hi); z=(x-x.mean()).abs().ge(3*sd) if sd>0 else pd.Series(False,index=x.index)
        filas.append(dict(columna=c,n=n,q1=q1,q3=q3,iqr=iqr,lim_inf=lo,lim_sup=hi,media=x.mean(),sd_poblacional=sd,n_iqr=int(a.sum()),pct_iqr=100*a.mean(),n_z=int(z.sum()),pct_z=100*z.mean(),n_ambos=int((a&z).sum()),iqr_cero=iqr==0,sd_cero=sd==0))
    a=guardar(pd.DataFrame(filas),'atipicos')
    checks={'HEIGHT_IN_CM <100':dev.HEIGHT_IN_CM.lt(100),'HEIGHT_IN_CM fuera 150–215 (referencia anterior, no regla)':dev.HEIGHT_IN_CM.lt(150)|dev.HEIGHT_IN_CM.gt(215),'EDAD <15 o >45 (referencia anterior, no regla)':dev.EDAD.lt(15)|dev.EDAD.gt(45),'EDAD negativa':dev.EDAD.lt(0)}
    guardar(pd.DataFrame([dict(criterio=c,n=int(m.sum()),jugadores=dev.loc[m,'PLAYER_ID'].nunique()) for c,m in checks.items()]),'dominios')
    cols=['MARKET_VALUE_IN_EUR','EDAD','HEIGHT_IN_CM','MINUTOS_365D','MAX_TRANSFER_FEE_HIST','GOLES_365D']
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,c in zip(axes.flat,cols): ax.boxplot(dev[c].dropna(),vert=False,flierprops={'markersize':1,'alpha':.15}); ax.set_title(c,fontsize=9); ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    figura(fig,'boxplots_iqr')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for ax,c in zip(axes.flat,cols): ax.hist(dev[c].dropna(),bins=50,color=AZUL); ax.set_title(c,fontsize=9)
    figura(fig,'distribuciones')
    fig,axes=plt.subplots(2,2,figsize=(9,6))
    for i,c in enumerate(['MARKET_VALUE_IN_EUR','MAX_TRANSFER_FEE_HIST']):
        x=dev[c].dropna(); axes[i,0].hist(x/1e6,bins=60,color=AZUL); axes[i,0].set_title(c+' (M EUR)',fontsize=9); axes[i,1].hist(np.log1p(x[x.ge(0)]),bins=60,color=AZUL); axes[i,1].set_title('log(1 + '+c+')',fontsize=9)
    figura(fig,'original_vs_log')
    return a


def relacion(x,y):
    ok=x.notna()&y.notna(); a=x[ok]; b=y[ok]; n=len(a)
    if n<2 or a.nunique()<2 or b.nunique()<2: return n,np.nan,np.nan
    return n,a.corr(b),a.rank().corr(b.rank())


def correlaciones(lab,num):
    y=lab[OBJETIVO]; rows=[]; anual=[]
    for c in num:
        x=lab[c]; n,p,s=relacion(x,y); m=x.isna(); _,mp,_=relacion(m.astype(int),y)
        rows.append(dict(columna=c,n_pares=n,pearson=p,spearman=s,corr_nulo=mp,prevalencia_nulo_pct=100*y[m].mean(),prevalencia_presente_pct=100*y[~m].mean(),n_nulo=int(m.sum())))
        for year,g in lab.groupby('ANIO_VALORACION'):
            n1,p1,s1=relacion(g[c],g[OBJETIVO]); anual.append(dict(columna=c,anio=year,n_pares=n1,pearson=p1,spearman=s1))
    r=pd.DataFrame(rows); r['abs_spearman']=r.spearman.abs(); r=r.sort_values('abs_spearman',ascending=False)
    a=pd.DataFrame(anual); guardar(a,'correlacion_anual'); sg=a.merge(r[['columna','spearman']],on='columna',suffixes=('_anual','_global')).dropna(subset=['spearman_anual','spearman_global']); sg['mismo_signo']=np.sign(sg.spearman_anual)==np.sign(sg.spearman_global)
    r=r.merge(sg.groupby('columna').mismo_signo.agg(anios_validos='size',fraccion_mismo_signo='mean'),on='columna',how='left'); guardar(r,'correlacion_objetivo')
    x=lab[num]; print('Matrices por pares: Pearson y Spearman',flush=True)
    # Pearson y número de pares exactos; Spearman reordena cada par sobre sus casos completos.
    p=x.corr(method='pearson'); guardar(p,'correlacion_pearson',True)
    valid=x.notna().to_numpy(dtype=np.float64); counts=valid.T@valid; del valid
    guardar(pd.DataFrame(counts.astype('int64'),index=num,columns=num),'correlacion_pares',True)
    s=x.corr(method='spearman'); guardar(s,'correlacion_spearman',True)
    upper=np.triu(np.ones(s.shape,dtype=bool),1); pairs=s.where(upper).stack().rename('spearman').reset_index(); pairs.columns=['columna_a','columna_b','spearman']; pairs['abs_spearman']=pairs.spearman.abs(); guardar(pairs.sort_values('abs_spearman',ascending=False),'redundancias')
    top=r.dropna(subset=['spearman']).head(15).iloc[::-1]; fig,ax=plt.subplots(figsize=(8,6)); ax.barh(top.columna,top.spearman,color=AZUL); ax.axvline(0,color='grey'); ax.set_xlabel('Spearman con target'); figura(fig,'correlacion_objetivo')
    cols=r.dropna(subset=['spearman']).head(20).columna.tolist(); fig,ax=plt.subplots(figsize=(10,9)); im=ax.imshow(s.loc[cols,cols],vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(cols)),cols,rotation=90,fontsize=7); ax.set_yticks(range(len(cols)),cols,fontsize=7); fig.colorbar(im,ax=ax,shrink=.7); figura(fig,'correlaciones')
    fig,ax=plt.subplots(figsize=(9,4));
    for c in cols[:6]:
        g=a[a.columna.eq(c)]; ax.plot(g.anio,g.spearman,marker='o',label=c)
    ax.axhline(0,color='grey',lw=.7); ax.set_ylabel('Spearman'); ax.legend(fontsize=7,ncol=2); figura(fig,'correlacion_anual')
    return r


def agrupar(lab, variable, grupos):
    g=pd.DataFrame({'grupo':grupos.astype('string').fillna('(NULL)'), 'y':lab[OBJETIVO], 'jugador':lab.PLAYER_ID})
    a=g.groupby('grupo').agg(n=('y','size'),positivos=('y','sum'),jugadores=('jugador','nunique')).reset_index(); a['prevalencia_pct']=100*a.positivos/a.n; a.insert(0,'variable',variable); return a


def segmentos(dev,lab,num,cats):
    cat=[]; cram=[]
    for c in cats:
        a=agrupar(lab,c,lab[c]); cat.append(a)
        # V de Cramér descriptiva, sin p-valores; IDs no se tratan como variables continuas.
        mat=np.column_stack([a.n-a.positivos,a.positivos]); exp=mat.sum(1)[:,None]*mat.sum(0)[None,:]/mat.sum(); chi=np.divide((mat-exp)**2,exp,out=np.zeros_like(exp,dtype=float),where=exp>0).sum(); k=min(mat.shape)-1
        cram.append(dict(columna=c,n=len(lab),categorias=len(a),v_cramer=np.sqrt(chi/(len(lab)*k)) if k else np.nan))
    cat=guardar(pd.concat(cat,ignore_index=True),'analisis_categoricas'); guardar(pd.DataFrame(cram),'cramer')
    age=pd.cut(lab.EDAD,[-np.inf,18,21,24,27,30,33,36,np.inf],right=False)
    value=pd.cut(lab.MARKET_VALUE_IN_EUR,[0,1e5,2.5e5,5e5,1e6,5e6,np.inf]); mins=pd.cut(lab.MINUTOS_365D,[-1,0,450,900,1800,2700,3600,np.inf]);
    bands={'EDAD':age,'VALOR':value,'MINUTOS_365D':mins,'N_TRANSFER_HIST':pd.cut(lab.N_TRANSFER_HIST,[-1,0,1,3,5,np.inf]),'SUST_LESION_365D':pd.cut(lab.SUST_LESION_365D,[-1,0,1,np.inf]),'COBERTURA_MINUTOS':lab.MINUTOS_365D.notna().map({True:'presente',False:'ausente'})}
    # Ratios exclusivamente temporales en memoria, no se guardan a nivel fila.
    for h in (6,12,18):
        r=lab.MARKET_VALUE_IN_EUR/lab[f'VALOR_PREVIO_{h}M_EUR'].where(lambda x:x.gt(0))-1
        bands[f'RETORNO_{h}M']=pd.cut(r,[-np.inf,-.3,-.1,0,.1,.3,np.inf],right=False)
    r=lab.MINUTOS_180D/lab.MINUTOS_180D_ANTERIORES.where(lambda x:x.gt(0))-1; bands['CAMBIO_MINUTOS_180D']=pd.cut(r,[-np.inf,-1/3,0,1/3,np.inf],right=False)
    r=lab.MARKET_VALUE_IN_EUR/lab.CLUB_VALOR_MEDIANO_EUR.where(lambda x:x.gt(0)); bands['VALOR_RELATIVO_CLUB']=pd.cut(r,[0,.5,1,2,5,np.inf]);
    for c in ('FECHA_ULT_PARTIDO','FECHA_ULT_TRANSFER'):
        days=(lab.VALUATION_DATE-lab[c]).dt.days; bands[c+'_RECENCIA']=pd.cut(days,[0,90,180,365,730,np.inf],include_lowest=True)
    seg=guardar(pd.concat([agrupar(lab,c,g) for c,g in bands.items()],ignore_index=True),'analisis_segmentos')
    multi=guardar(pd.concat([agrupar(lab,'EDAD_X_POSICION',age.astype('string')+' | '+lab.POSITION.astype('string')),agrupar(lab,'EDAD_X_RETORNO_12M',age.astype('string')+' | '+bands['RETORNO_12M'].astype('string')),agrupar(lab,'LIGA_X_ANIO',lab.COMPETITION_ID.astype('string')+' | '+lab.ANIO_VALORACION.astype('string'))],ignore_index=True),'multivariado')
    anual=dev.groupby('ANIO_VALORACION').agg(n=('PLAYER_ID','size'),jugadores=('PLAYER_ID','nunique'),valor_mediano=('MARKET_VALUE_IN_EUR','median'),edad_mediana=('EDAD','median'),cobertura_minutos=('MINUTOS_365D',lambda x:100*x.notna().mean()),cobertura_valor_12m=('VALOR_PREVIO_12M_EUR',lambda x:100*x.notna().mean())); anual=anual.join(lab.groupby('ANIO_VALORACION')[OBJETIVO].agg(etiquetadas='size',positivos='sum',prevalencia_pct=lambda x:100*x.mean())); guardar(anual,'anual',True)
    cover=dev.groupby(['ANIO_VALORACION','COMPETITION_ID'],dropna=False).MINUTOS_365D.agg(n='size',cobertura=lambda x:100*x.notna().mean()).reset_index(); guardar(cover,'cobertura_liga_anio'); top=dev.COMPETITION_ID.value_counts().head(12).index; mat=cover.pivot(index='COMPETITION_ID',columns='ANIO_VALORACION',values='cobertura').reindex(top); fig,ax=plt.subplots(figsize=(9,5)); im=ax.imshow(mat,vmin=0,vmax=100,cmap='Blues',aspect='auto'); ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=45); ax.set_yticks(range(len(mat)),mat.index); fig.colorbar(im,ax=ax,label='% minutos conocidos'); figura(fig,'cobertura_liga_anio')
    return seg,cat,anual


def ordenar_intervalos(g):
    if g.grupo.str.match(r'^[\[(]-?(?:inf|\d)').any():
        orden=pd.to_numeric(g.grupo.str.extract(r'^[\[(]([^,]+),')[0],errors='coerce')
        return g.assign(_orden=orden).sort_values('_orden',kind='stable').drop(columns='_orden')
    return g


def graficos_segmentos(seg,cat):
    def barras(ax,g):
        g=g[g.n.ge(100)].copy(); g=ordenar_intervalos(g); ax.bar(range(len(g)),g.prevalencia_pct,color=AZUL); ax.set_xticks(range(len(g)),g.grupo,rotation=45,ha='right',fontsize=7); ax.set_ylim(0,100); ax.set_title(g.variable.iloc[0] if len(g) else '',fontsize=9); ax.set_ylabel('% positivos')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,c in zip(axes,['EDAD','VALOR','MINUTOS_365D']): barras(ax,seg[seg.variable.eq(c)])
    figura(fig,'edad_valor_minutos')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,c in zip(axes,['COMPETITION_ID','POSITION','MES_VALORACION']): barras(ax,cat[cat.variable.eq(c)].sort_values('n',ascending=False).head(12) if c=='COMPETITION_ID' else cat[cat.variable.eq(c)].sort_values('grupo',key=lambda s:s.astype(int) if c=='MES_VALORACION' else s))
    figura(fig,'liga_posicion_mes')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,c in zip(axes,['RETORNO_12M','CAMBIO_MINUTOS_180D','VALOR_RELATIVO_CLUB']): barras(ax,seg[seg.variable.eq(c)])
    figura(fig,'hipotesis_derivadas')


def completar(dev,lab,num,cats,cat):
    # Descriptivos de fechas auxiliares, sin convertir fechas a magnitudes predictivas.
    fechas=[c for c in dev if pd.api.types.is_datetime64_any_dtype(dev[c]) and c not in AUDITORIA]
    guardar(pd.DataFrame([dict(columna=c,n=int(dev[c].notna().sum()),min=dev[c].min(),max=dev[c].max()) for c in fechas]),'descriptivos_fechas')
    rows=[]
    for y,g in lab.groupby(OBJETIVO):
        for c in num:
            x=g[c].dropna(); rows.append(dict(clase=int(y),columna=c,n=len(x),media=x.mean(),mediana=x.median(),std=x.std()))
    guardar(pd.DataFrame(rows),'comparacion_clases')
    # Nulos por categoría para todas las columnas históricas, no solo numéricas.
    cols=[c for c in dev if c not in AUDITORIA]
    rows=[]
    for c in ['ANIO_VALORACION','COMPETITION_ID','POSITION']:
        for k,g in dev.groupby(c,dropna=False):
            for col,v in g[cols].isna().sum().items(): rows.append(dict(segmento=c,categoria=k,columna=col,n=len(g),nulos=v,nulos_pct=100*v/len(g)))
    guardar(pd.DataFrame(rows),'nulos_segmentos')
    # Matriz adicional para cobertura por liga; ponderada por observación.
    cobertura=dev.groupby('COMPETITION_ID',dropna=False).MINUTOS_365D.agg(n='size',cobertura=lambda x:100*x.notna().mean()).reset_index()
    guardar(cobertura,'cobertura_ligas')
    # La misma lectura de los resultados permite regenerar las figuras sin repetir cálculos.
    graficos_segmentos(pd.read_csv(CSVS/'06_analisis_segmentos.csv'),pd.read_csv(CSVS/'06_analisis_categoricas.csv'))
    # Asegurar orden temporal correcto y mostrar que 2022 es parcial.
    a=pd.read_csv(CSVS/'06_anual.csv'); fig,ax=plt.subplots(figsize=(8,4)); ax.plot(a.ANIO_VALORACION,a.prevalencia_pct,marker='o',label='Prevalencia (etiquetadas)'); ax.plot(a.ANIO_VALORACION,a.cobertura_minutos,marker='s',label='Minutos disponibles (desarrollo)'); ax.set_ylabel('%'); ax.set_xlabel('Año base (2022 parcial)'); ax.legend(); figura(fig,'evolucion_anual')
    at=pd.read_csv(CSVS/'06_atipicos.csv'); vacias=[c for c in num if dev[c].isna().all()]; faltan=[c for c in vacias if c not in set(at.columna)];
    if faltan: guardar(pd.concat([at,pd.DataFrame({'columna':faltan,'n':0,'iqr_cero':False,'sd_cero':False})],ignore_index=True),'atipicos')
    # Bloques: solo medidas numéricas; un 0 registrado no garantiza cobertura real.
    block=dev[num].notna().mean().mul(100).groupby(cat.loc[num,'bloque'].str.replace(r'\..*','',regex=True)).agg(['mean','min','max']); guardar(block,'cobertura_bloques',True)
    fig,ax=plt.subplots(figsize=(7,3.5)); ax.bar(block.index,block['mean'],color=AZUL); ax.set_ylim(0,105); ax.set_ylabel('% no nulos (media de columnas numéricas)'); ax.bar_label(ax.containers[0],fmt='%.1f'); figura(fig,'cobertura_bloques')


def hallazgos():
    def leer(n): return pd.read_csv(CSVS/f'06_{n}.csv')
    seg=leer('analisis_segmentos').set_index(['variable','grupo']); at=leer('atipicos').set_index('columna'); obj=leer('objetivo').set_index('clase'); p=leer('perfil_columnas').set_index('columna'); corr=leer('correlacion_objetivo').set_index('columna'); dom=leer('dominios').set_index('criterio'); an=leer('anual'); cov=leer('cobertura_ligas').set_index('COMPETITION_ID')
    def tasa(v,g): return seg.loc[(v,g),'prevalencia_pct']
    findings=[
        ('H01','Desbalance',f"{int(obj.loc[1,'n']):,} positivos de {int(obj.n.sum()):,}; {obj.loc[1,'pct']:.2f}%",'Comparar AP/recall/precision, ponderación de clases y baseline; no asumir balance artificial.'),
        ('H02','Edad no lineal',f"18–21: {tasa('EDAD','[18.0, 21.0)'):.2f}%; 33–36: {tasa('EDAD','[33.0, 36.0)'):.2f}%; ≥36: {tasa('EDAD','[36.0, inf)'):.2f}%",'Probar edad cuadrática e interacciones con posición; evaluar subgrupos.'),
        ('H03','Trayectoria de valor',f"Retorno 12m <−30%: {tasa('RETORNO_12M','[-inf, -0.3)'):.2f}%; retorno ≥+30%: {tasa('RETORNO_12M','[0.3, inf)'):.2f}%",'Construir retornos 6/12/18 meses y drawdown usando solo pasado.'),
        ('H04','Cobertura deportiva desigual',f"MINUTOS_365D ausentes: {p.loc['MINUTOS_365D','nulos_dev_pct']:.2f}% en desarrollo; prevalencia ausentes {tasa('COBERTURA_MINUTOS','ausente'):.2f}% vs presentes {tasa('COBERTURA_MINUTOS','presente'):.2f}%; GB1 {cov.loc['GB1','cobertura']:.2f}% vs ARG1 {cov.loc['ARG1','cobertura']:.2f}% de disponibilidad",'Indicadores de cobertura, no imputar ausencia como cero actividad; evaluar por liga y cobertura.'),
        ('H05','Participación cambia',f"Caída de minutos >1/3: {tasa('CAMBIO_MINUTOS_180D','[-inf, -0.333)'):.2f}%; aumento ≥1/3: {tasa('CAMBIO_MINUTOS_180D','[0.333, inf)'):.2f}%",'Construir tendencia de minutos con denominador positivo, ambas ventanas conocidas; comparar con heurística.'),
        ('H06','Cola económica y anomalías',f"Valor de mercado: IQR {at.loc['MARKET_VALUE_IN_EUR','pct_iqr']:.2f}%, Z {at.loc['MARKET_VALUE_IN_EUR','pct_z']:.2f}%; alturas <100 cm: {int(dom.loc['HEIGHT_IN_CM <100','n'])} filas",'Excluir filas con altura <100 cm o edad fuera de [15,45] en copia depurada; conservar extremos económicos y probar log1p.'),
        ('H07','Valor relativo al club',f"Ratio ≤0.5: {tasa('VALOR_RELATIVO_CLUB','(0.0, 0.5]'):.2f}%; ratio >5: {tasa('VALOR_RELATIVO_CLUB','(5.0, inf]'):.2f}%",'Construir ratio respecto a mediana histórica de compañeros, comprobar aporte adicional al valor absoluto.'),
        ('H08','Temporalidad',f"Prevalencia anual {an.prevalencia_pct.min():.2f}–{an.prevalencia_pct.max():.2f}%; cobertura minutos {an.cobertura_minutos.min():.2f}–{an.cobertura_minutos.max():.2f}%",'Validación temporal, monitorear cambios de distribución; examinar mes y recencia.'),
        ('H09','Correlación marginal',f"N_VALORACIONES_HIST rho={corr.loc['N_VALORACIONES_HIST','spearman']:.3f}; EDAD rho={corr.loc['EDAD','spearman']:.3f}; MARKET_VALUE Pearson={corr.loc['MARKET_VALUE_IN_EUR','pearson']:.3f}, Spearman={corr.loc['MARKET_VALUE_IN_EUR','spearman']:.3f}",'No seleccionar por correlación sola; estudiar redundancia y valor añadido mediante CV posterior.'),
        ('H10','Columnas sin información',f"MINUTOS_SELECCION_365D: {p.loc['MINUTOS_SELECCION_365D','nulos_dev_pct']:.0f}% nulos en desarrollo; partidos de selección constantes",'Marcar para revisión de elegibilidad y selección en etapa 08, no eliminarlas aquí.')]
    return guardar(pd.DataFrame(findings,columns=['id','hallazgo','evidencia','consecuencia']),'hallazgos')


def hash_archivo(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()


def hash_obt():
    return hash_archivo(PROCESADOS/'05_dataset_base.csv')

def manifest():
    archivos=[str(p.relative_to(RAIZ)) for p in sorted(list(CSVS.glob('06_*.csv'))+list(FIGS.glob('06_*.png')))]
    data={'sha256_obt':hash_obt(),'inicio':str(INICIO.date()),'corte_madurez_exclusivo':str(CORTE.date()),'archivos':archivos,'sha256_codigo':hashlib.sha256((RAIZ/'src/eda.py').read_bytes()).hexdigest()}
    data.update(sha256_depuracion=hash_archivo(RAIZ/'src/depuracion.py'), sha256_eventos=hash_archivo(GOLD/'fact_match_event.csv'), sha256_depurado=hash_archivo(SALIDA))
    (CSVS/'06_manifest.json').write_text(json.dumps(data,indent=2),encoding='utf-8')


def asegurar_resultados(regenerar=False):
    path=CSVS/'06_manifest.json'
    m=json.loads(path.read_text()) if path.exists() else {}
    if regenerar or not m or m.get('sha256_obt')!=hash_obt() or m.get('sha256_codigo')!=hashlib.sha256((RAIZ/'src/eda.py').read_bytes()).hexdigest() or not all((RAIZ/p).exists() for p in m['archivos']): main()
    elif not SALIDA.exists() or m.get('sha256_depuracion')!=hash_archivo(RAIZ/'src/depuracion.py') or m.get('sha256_eventos')!=hash_archivo(GOLD/'fact_match_event.csv') or m.get('sha256_depurado')!=hash_archivo(SALIDA):
        depurar(); manifest()
    else: print('Resultados reproducibles: hashes de OBT, eventos, depuración y código verificados.')

def main():
    dev,lab,num,cats,cat=cargar(); descriptivos(dev,lab,num,cats,cat); atipicos(dev,num); segmentos(dev,lab,num,cats); correlaciones(lab,num); completar(dev,lab,num,cats,cat); hallazgos(); depurar(); manifest(); print('EDA finalizada',flush=True)
