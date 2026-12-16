"""Regenerate paper-ready vector figures and the body of the main LaTeX table.
Requires Python 3.10+, NumPy, Matplotlib, and an installed copy of Times New Roman.
The shipped PDFs already embed the font. No Python step is needed for LaTeX.
"""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import csv
import json
import os
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
(ROOT / "tables").mkdir(exist_ok=True)
if os.environ.get("TIMES_NEW_ROMAN"):
    fm.fontManager.addfont(os.environ["TIMES_NEW_ROMAN"])
face = "Times New Roman"
ttf = fm.findfont(fm.FontProperties(family=face), fallback_to_default=False)
assert fm.FontProperties(fname=ttf).get_name() == face
print("Chart typeface:", ttf)
mpl.rcParams.update({
    "font.family": face, "font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.usetex": False, "axes.unicode_minus": True, "axes.linewidth": .55,
    "axes.edgecolor": "#455262", "text.color": "#14191d", "axes.labelcolor": "#14191d",
    "xtick.color": "#14191d", "ytick.color": "#14191d", "xtick.major.size": 2.4,
    "ytick.major.size": 2.4, "xtick.major.width": .55, "ytick.major.width": .55,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.linewidth": .39, "grid.color": "#D1D6D9", "legend.frameon": False,
    "savefig.facecolor": "white", "axes.labelpad": 2, "xtick.major.pad": 2,
    "ytick.major.pad": 2,
})
with (ROOT / "data" / "results.csv").open(encoding="utf-8-sig",newline="") as f:
    rows = list(csv.DictReader(f))
stats = json.loads((ROOT / "data" / "paired.json").read_text(encoding="utf-8"))
families = {"MEMIT": ("memit1", "W1"), "AlphaEdit": ("AE1pool", "AEdimL1")}
sizes = [1, 10, 100]
by_id = {(int(row["B"]),row["method"]):row for row in rows}
recs = {(r["family"],r["B"]):r for r in stats["comparisons"]}
assert len(by_id)==len(rows)==12 and len(recs)==6
for family, (direct, adapted) in families.items():
    for b in sizes:
        u,v = by_id[b,direct],by_id[b,adapted]
        assert int(u["n"]) == int(v["n"]) == 200
        for metric in ["PGEN", "NS"]:
            pair = recs[family,b]["paired"][metric]
            np.testing.assert_allclose([float(u[metric]),float(v[metric]),float(v[metric])-float(u[metric])],
                                       [pair["original"],pair["adapted"],pair["diff"]])
    for method in [direct,adapted]:
        np.testing.assert_allclose(stats["round_readout"][method]["PS"][-1],float(by_id[1,method]["PS"]))

def fmt(value,precision=2):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-precision),rounding=ROUND_HALF_UP))

# Each data cell is scored in its own solver / batch-size pair.
PRIMARY = [("ES",2,1), ("GEN",2,1), ("PS",2,1), ("PGEN",2,1),
           ("NS",2,1), ("dmc_neighborhood",3,-1)]
EXTRA = [("NS_loss",2,-1), ("KL",5,-1), ("TOP",2,1), ("dNLL",5,-1)]

def rated(row,other,fields):
    cells=[]
    for field,places,direction in fields:
        val=fmt(row[field],places)
        if direction*Decimal(row[field]) >= direction*Decimal(other[field]):
            val=r"\textbf{"+val+"}"
        cells.append(val)
    return cells

def table():
    lines=["% From data/results.csv. Bold = better of Direct and Adapted for the same solver and B.",
           r"\newcommand{\MainRows}{%"]
    for b in sizes:
        if b!=sizes[0]:
            lines.append(r"\midrule")
        for family,methods in families.items():
            if family=="AlphaEdit":
                lines.append(r"\addlinespace[2.3pt]")
            for j,method in enumerate(methods):
                batch=r"\multirow{4}{*}{"+str(b)+"}" if j==0 and family=="MEMIT" else ""
                solver=r"\multirow{2}{*}{"+family+"}" if j==0 else ""
                vals=rated(by_id[b,method],by_id[b,methods[1-j]],PRIMARY)
                lines.append(" & ".join([batch,solver,("Direct","Adapted")[j]]+vals)+r" \\")
    lines.extend(["}", "", r"\newcommand{\ExtraRows}{%"])
    for family,methods in families.items():
        if family=="AlphaEdit":
            lines.append(r"\midrule")
        lines.append(r"\multicolumn{6}{@{}l}{\textit{"+family+r"}} \\[1pt]")
        for b in sizes:
            if b!=1:
                lines.append(r"\addlinespace[2pt]")
            for j,method in enumerate(methods):
                batch=r"\multirow{2}{*}{"+str(b)+"}" if j==0 else ""
                vals=rated(by_id[b,method],by_id[b,methods[1-j]],EXTRA)
                lines.append(" & ".join([batch,("Direct","Adapted")[j]]+vals)+r" \\")
    lines.append("}")
    (ROOT/"tables"/"main_rows.tex").write_text("\n".join(lines)+"\n",encoding="utf8")

# Color and marker shape always identify the solver. Hollow/filled marks
# discriminate direct and adapted transfer in the first two plots.
INK, SOFT = "#17212F", "#556272"
STYLE = {"MEMIT": ("#235D99","o"), "AlphaEdit": ("#B14C18","s")}
WIDTH=3.03
def save(fig,name):
    fig.savefig(FIG/(name+".pdf"),metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    plt.close(fig)

def plot_point(ax,x,y,c,m,full):
    ax.plot(x,y,marker=m,markersize=4.5 if m=="o" else 4.1,markeredgewidth=1.0,
            color=c,mfc=c if full else "white",zorder=5,ls="none")

def changes():
    # An arrow joins two measured points. It does not trace a fitted frontier.
    fig=plt.figure(figsize=(WIDTH,2.05))
    ax=fig.add_axes([.161,.207,.803,.764])
    ax.set(xlim=(16,89),ylim=(68,92),xticks=[20,30,40,50,60,70,80],
           yticks=[70,75,80,85,90],xlabel="Paraphrase generation (%)",ylabel="Old-answer preference (NS, %)")
    ax.grid(True,ls=(0,(2,2)))
    locs={"MEMIT":[(-23,10,"left"),(3,-10,"right")],
          "AlphaEdit":[(1,10,"left"),(6,0,"left")]}
    for fam,methods in families.items():
        c,m=STYLE[fam]
        p=[(float(by_id[1,a]["PGEN"]),float(by_id[1,a]["NS"])) for a in methods]
        arr=FancyArrowPatch(*p,arrowstyle="-|>",shrinkA=4,shrinkB=4,
                            mutation_scale=10,linewidth=1.35,color=c,zorder=3)
        ax.add_patch(arr)
        for i,(x,y) in enumerate(p):
            plot_point(ax,x,y,c,m,i)
            dx,dy,align=locs[fam][i]
            label=("Adapted " if i else "Direct ")+fam
            if fam=="AlphaEdit" and i: label="Adapted\nAlphaEdit"
            ax.annotate(label,(x,y),xytext=(dx,dy),textcoords="offset points",ha=align,
                        va="center",color=c,fontsize=8.6,linespacing=1.03,
                        bbox={"facecolor":"white","alpha":.85,"edgecolor":"none","pad":.3})
    save(fig,"transfer_tradeoff")

def trajectory():
    fig=plt.figure(figsize=(WIDTH,1.98))
    for i,(fam,methods) in enumerate(families.items()):
        ax=fig.add_axes([.147+.436*i,.205,.381,.638])
        ax.set(xlim=(.72,4.3),ylim=(20,104),xticks=[1,2,3,4],
               xticklabels=["T1","T2","T3","T4"],yticks=[20,40,60,80,100])
        if not i: ax.set_ylabel("Paraphrase preference (%)")
        else: ax.tick_params(labelleft=False)
        ax.tick_params(labelsize=8.2)
        ax.grid(axis="y")
        c,m=STYLE[fam]
        ax.set_xlabel(fam,color=c,fontsize=9.6,labelpad=2.6)
        for j,method in enumerate(methods):
            y=stats["round_readout"][method]["PS"]
            ax.plot([1,2,3,4],y,color=c,lw=1.35,ls="-" if j else (0,(3.5,2)),zorder=3)
            for x,z in enumerate(y,1):
                plot_point(ax,x,z,c,m,j)
            ax.annotate(fmt(y[-1],2).rstrip("0").rstrip("."),(4,y[-1]),
                        xytext=(0,-10),textcoords="offset points",color=c,ha="right",
                        va="center",fontsize=8.5,bbox={"facecolor":"white","edgecolor":"none","pad":.13})
    handles=[Line2D([],[],lw=1.35,color=INK,ls="--" if j==0 else "-",label=lab)
             for j,lab in enumerate(["Direct","Adapted"])]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.54,.996),borderaxespad=0,
               handlelength=2,handletextpad=.5,columnspacing=1.8,ncol=2,fontsize=9)
    save(fig,"loop_preference")

def joint():
    # Each cell shows a joint count, on a common 0--70 scale.
    fig=plt.figure(figsize=(WIDTH,1.68))
    for k,fam in enumerate(families):
        c,_=STYLE[fam]
        cmap=LinearSegmentedColormap.from_list("cell",["#F4F6F8",c])
        ax=fig.add_axes([.186+.419*k,.209,.394,.659])
        a=np.asarray(recs[fam,1]["PGEN_by_NS_up_same_down"])
        assert a.shape==(3,3) and a.sum()==200
        ax.set(xlim=(0,3),ylim=(3,0),xticks=[.5,1.5,2.5],yticks=[.5,1.5,2.5])
        ax.set_xticklabels(["Up","Same","Down"])
        if k==0:
            ax.set_yticklabels(["Up","Same","Down"])
            ax.set_ylabel("ΔPGEN",labelpad=1.8)
        else:
            ax.tick_params(labelleft=False)
        ax.tick_params(axis="both",pad=1.7,length=0,labelsize=8.0)
        ax.set_title(fam,fontsize=9.4,color=c,pad=3.5)
        for spine in ax.spines.values(): spine.set_visible(False)
        for j in range(3):
            for i in range(3):
                n=int(a[j,i])
                col=cmap(n/70)
                ax.add_patch(Rectangle((i+.018,j+.018),.964,.964,facecolor=col,edgecolor="none"))
                ax.text(i+.5,j+.5,str(n),ha="center",va="center",fontsize=10.2,
                        color="white" if n>47 else (SOFT if n==0 else INK))
    fig.text(.594,.011,"ΔNS",va="bottom",ha="center",fontsize=9.0)
    save(fig,"fact_tradeoff")

def intervals():
    fig=plt.figure(figsize=(WIDTH,1.96))
    for j,(key,lab,limits,ticks) in enumerate([("PGEN","ΔPGEN (pp)",(15,58),[20,30,40,50]),
                                               ("NS","ΔNS (pp)",(-22,-2),[-20,-15,-10,-5])]):
        ax=fig.add_axes([.17+j*.434,.215,.38,.620])
        ax.set(ylim=(2.6,-.5),xlim=limits,xticks=ticks,yticks=[0,1,2],xlabel=lab)
        ax.tick_params(labelsize=8.3)
        if j==0:
            ax.set_yticklabels(["1","10","100"])
            ax.set_ylabel("Batch size",labelpad=1.8)
        else: ax.tick_params(axis="y",labelleft=False)
        ax.grid(axis="x")
        for gy in [.5,1.5]:
            ax.axhline(gy,color="#D6DDE4",lw=.42,ls=(0,(2,2)))
        for i,fam in enumerate(families):
            c,m=STYLE[fam]
            for k,b in enumerate(sizes):
                item=recs[fam,b]["paired"][key]
                y=k+(i-.5)*(.40 if b<100 else .49)
                if b<100:
                    lo,hi=item["ci"]
                    ax.hlines(y,lo,hi,lw=1,color=c)
                    ax.vlines([lo,hi],y-.079,y+.079,lw=.86,color=c)
                else:
                    for value in item["per_batch_diff"].values():
                        ax.plot(value,y+.079,marker="D",ms=3.05,mew=.80,
                                mfc="white",mec=c,ls="none",zorder=4)
                ax.plot(item["diff"],y if b<100 else y-.08,marker=m,ms=4.1 if i==0 else 3.8,color=c,
                        markeredgewidth=.4,mec="white",zorder=3)
    handles=[Line2D([],[],marker=m,color=c,ms=4.5,ls="none",label=fam) for fam,(c,m) in STYLE.items()]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.543,1.0),borderaxespad=0,
               handlelength=.8,handletextpad=.32,columnspacing=1.65,ncol=2,fontsize=9)
    save(fig,"paired_intervals")

if __name__=="__main__":
    table()
    changes()
    trajectory()
    joint()
    intervals()
