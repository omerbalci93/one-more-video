"""Rebuild the two aggregate charts with the original private export."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from evaluate import evaluate, load
from audit_history import load_history
from prepare_history import parse, ROOT

INK = "#132E48"
TEAL = "#007876"
ORANGE = "#B64820"


def draw(report, scores):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"text.color":INK, "axes.labelcolor":INK, "xtick.color":INK,
                         "ytick.color":INK, "font.size":11})
    fig, ax = plt.subplots(figsize=(10,3.8))
    fig.subplots_adjust(top=.69,bottom=.18,left=.24,right=.98)
    fig.text(.04,.89,"One guess beat both history models",weight="bold",fontsize=19)
    fig.text(.04,.78,f"Correct next-cluster predictions   /   {len(scores):,} targets across "
             f"{scores.session.nunique()} later sessions",fontsize=12)
    values = scores[["hit0","hit1","hit5"]].mean().to_numpy()
    bars = ax.barh(["Most frequent cluster","Last video","Last five videos"],values,
                   color=[TEAL,INK,INK],height=.62)
    ax.invert_yaxis()
    ax.bar_label(bars,labels=[f"{v:.1%}   ({round(v*len(scores)):,})" for v in values],
                 padding=7,weight="bold")
    ax.set_xlim(0,.31)
    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(length=0,pad=8)
    fig.text(.04,.06,"All three methods guessed the same targets. The baseline always chose the most common training label.")
    fig.savefig(folder/"final.png",dpi=145)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10,5.1))
    fig.subplots_adjust(top=.77,bottom=.21,left=.27,right=.84)
    fig.text(.04,.91,"Does the five-video advantage hold up?",weight="bold",fontsize=18)
    fig.text(.04,.83,"Accuracy difference in percentage points   /   Paired 95% session bootstrap intervals")
    labels = ["Primary · 45 min","Equal session weights","Drop largest contributor",
              "6–20 starts","21–50 starts","51+ starts","30 min gap","60 min gap","Omit ads"]
    ax.axvline(0,color=INK,ls="--",lw=1)
    for i,row in enumerate(report.itertuples()):
        color = TEAL if i==0 else "#577189"
        ax.plot([row.low,row.high],[i,i],color=color,lw=2.5)
        ax.scatter(row.diff,i,color=color,s=65 if i==0 else 35,zorder=3)
        ax.text(1.03,i,f"{row.diff:+.2f}",transform=ax.get_yaxis_transform(),va="center",
                weight="bold" if i==0 else "normal")
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set_xlim(-4,6.5)
    ax.set_xticks([-4,-2,0,2,4,6])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    fig.text(.27,.081,"← Favors one",weight="bold")
    fig.text(.84,.081,"Favors five →",ha="right",weight="bold")
    fig.text(.04,.019,"Only the first row is the primary test. Other rows are exploratory checks.",fontsize=10)
    fig.savefig(folder/"robustness.png",dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    draw(*evaluate(load(),parse(load_history(args.history))))
