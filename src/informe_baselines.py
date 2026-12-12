"""Figuras reproducibles de CV, no holdout."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import FIGS


def figuras(R,K):
    FIGS.mkdir(exist_ok=True,parents=True)
    val=R[R.rol.eq('val')]
    fig,ax=plt.subplots(figsize=(7.5,4))
    for nombre,g in val.groupby('modelo'):
        ax.plot(g.fold.astype(str),g.roc_auc,marker='o',label=nombre)
    ax.set(xlabel='Fold de validación',ylabel='ROC-AUC',ylim=(0.45,0.7),title='Líneas base: discriminación por año'); ax.legend(); fig.tight_layout(); fig.savefig(FIGS/'10_roc_auc_folds.png',dpi=160); plt.close(fig)
    k=K[K.rol.eq('val') & K.presupuesto.str.startswith('top_')]
    fig,ax=plt.subplots(figsize=(7.5,4))
    for nombre,g in k.groupby('modelo'):
        g=g.groupby('presupuesto').cobertura_monetaria.agg(['mean','std']); ax.errorbar([10,20,30],g['mean']*100,yerr=g['std']*100,marker='o',capsize=3,label=nombre)
    ax.set(xlabel='Presupuesto de alertas (%)',ylabel='Cobertura monetaria (%)',ylim=(0,100),title='Cobertura monetaria a igual presupuesto'); ax.legend(); fig.tight_layout(); fig.savefig(FIGS/'10_cobertura_topk.png',dpi=160); plt.close(fig)
