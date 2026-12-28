"""Produce the final report figure directly from the verified CSVs."""
import ast
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd


def plot():
    a=pd.read_csv("reports/team_metrics.csv",dtype={"mask":str})
    b=pd.read_csv("reports/final_metrics.csv")
    a=a[(a.corpus=="paderborn")&(a["mask"]=="111")]
    b=b[b["mode"]=="N09_M07_F10"]
    fig,axes=plt.subplots(1,2,figsize=(12,4.3))
    fig.subplots_adjust(top=.71,bottom=.24,left=.16,right=.965,wspace=.59)
    fig.suptitle("Paderborn  /  900 об/мин",x=.035,y=.975,ha="left",weight="bold",fontsize=19)
    fig.text(.035,.84,"Macro-F1   ·   точка — отдельный запуск   ·   столбец — среднее",fontsize=11)
    for ax,df,labels,title in [
        (axes[0],a,{"LR":"Бейзлайн","channel":"Внимание","joint":"Оба модуля"},"Знакомые подшипники"),
        (axes[1],b,{"B":"Без адаптера","S":"С адаптером"},"Новые подшипники")]:
        ax.set_title(title,loc="left",fontsize=14,pad=14,weight="bold")
        for i,(key,label) in enumerate(labels.items()):
            f=df.loc[df.model==key,"macro_f1"].to_numpy()
            color="#007a75" if key in ("S","joint") else "#58738f"
            ax.barh(i,f.mean(),height=.52,color=color)
            ax.scatter(f,np.full(len(f),i),color="white",edgecolors="#192837",s=32,zorder=3)
            ax.text(.528,i,f"{f.mean():.3f}".replace(".",","),va="center",weight="bold",fontsize=12)
        ax.set_yticks(range(len(labels)),list(labels.values()),fontsize=11)
        ax.set_xlim(0,.61)
        ax.set_xticks([0,.1,.2,.3,.4,.5])
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x",alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.16,.06,"MantisPlus  ·  4 класса  ·  310 окон",fontsize=10)
    fig.text(axes[1].get_position().x0,.06,"Mantis-8M  ·  3 класса  ·  157 записей",fontsize=10)
    fig.savefig("reports/results.svg",metadata={"Date":None})
    fig.savefig("outputs/results.png",dpi=120)
    plt.close(fig)
    for k in ("B","S"):
        cm=np.stack([ast.literal_eval(v) for v in b[b.model==k].matrix])
        print(k,cm.sum(0).tolist())


if __name__=="__main__":
    plot()
