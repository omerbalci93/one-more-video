"""Render aggregate figures for the exploratory analysis."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from behavior import load_development, transitions, streaks, compare, bootstrap
from prepare_history import ROOT

INK, TEAL, ORANGE = "#153450", "#007B79", "#BB4E17"


def draw(d):
    folder = ROOT / "figures"
    folder.mkdir(exist_ok=True)
    counts, matrix = transitions(d)
    fig, ax = plt.subplots(figsize=(9.4, 6.4))
    cmap = LinearSegmentedColormap.from_list("ocean", ["#f4faf9","#95d7cd","#086e72","#112e4c"])
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=.21, aspect="auto")
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(matrix)), [f"{i}    ({n:,})" for i,n in counts.sum(axis=1).items()])
    ax.tick_params(length=0, pad=8, colors=INK)
    for i, row in enumerate(matrix.to_numpy()):
        ax.add_patch(Rectangle((i-.48,i-.48),.96,.96,fill=False,edgecolor=ORANGE,lw=2))
        for j, p in enumerate(row):
            ax.text(j,i,f"{p:.1%}",ha="center",va="center",fontsize=9,
                    color="white" if p>.121 else INK)
    ax.spines[:].set_visible(False)
    ax.set_title("Where does the next start take me?",color=INK,weight="bold",fontsize=17,
                 pad=57,loc="left")
    ax.text(0,1.093,"Current cluster (known outcomes) down the left   /   Next state across the top",
            transform=ax.transAxes,color=INK)
    ax.text(0,-.065,"Orange outlines mark repeats. End means a gap of at least 45 minutes.",
            transform=ax.transAxes,color=INK)
    fig.savefig(folder / "transitions.png",dpi=140,bbox_inches="tight")
    plt.close(fig)

    runs = streaks(d)
    known = runs[runs.outcome.ne("unknown")]
    outcomes = known.outcome.value_counts().reindex(["switch","stay","end"])
    scores, n = compare(d)
    by_session = scores.groupby("session").mean()
    lo,hi = bootstrap(scores.session, scores.hit5-scores.hit1)*100
    fig, (left,right) = plt.subplots(1,2,figsize=(11,3.7))
    fig.subplots_adjust(wspace=.55,top=.73,bottom=.23)
    for ax in (left,right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=INK)
        ax.set_xticks([])
        ax.invert_yaxis()
    for ax, values, names, title, limit in [
        (left, outcomes/len(known), ["Switch","Stay","End"], "After two in a row", .87),
        (right, scores[["hit0","hit1","hit5"]].mean(), ["Frequency","Last one","Last five"],
         "Can five beat one?", .23)]:
        bars=ax.barh(names,values,color=[INK,TEAL,ORANGE],height=.62)
        ax.bar_label(bars,labels=[f"{v:.1%}" for v in values],padding=5,weight="bold",color=INK)
        ax.set_xlim(0,limit)
        ax.set_title(title,loc="left",weight="bold",color=INK,fontsize=15,pad=13)
    left.text(0,-.17,f"{len(known):,} streaks with a known next outcome",transform=left.transAxes,color=INK)
    right.text(0,-.17,f"Accuracy on {len(scores):,} later development examples",transform=right.transAxes,color=INK)
    right.text(0,-.30,f"Five minus one: 95% interval {lo:+.1f} to {hi:+.1f} pp",transform=right.transAxes,color=INK)
    fig.suptitle("ONE MORE VIDEO?    /    DEVELOPMENT DATA    /    PROVISIONAL CLUSTERS",
                 fontsize=10,color=TEAL,weight="bold")
    fig.savefig(folder / "behavior.png",dpi=140,bbox_inches="tight")
    plt.close(fig)

    print("Streaks by next outcome",runs.outcome.value_counts().to_dict())
    print("Stay interval", bootstrap(known.session,known.outcome.eq("stay")))
    full = runs[runs.end.isin(["next","session_end"])]
    steps = np.arange(6)
    survival = np.array([full.extra.ge(k).mean() for k in steps])
    diagonal = np.diag(matrix.to_numpy())[full.topic.to_numpy()]
    expected = (diagonal[:, None] ** steps).mean(axis=0)
    fig, ax = plt.subplots(figsize=(8,3.5))
    ax.plot(steps+2, 100*survival, "o-", lw=2.5, color=TEAL, label="Observed complete streaks")
    ax.plot(steps+2, 100*expected, "s--", color=ORANGE, label="First-order Markov estimate")
    ax.set_yscale("log")
    ax.set_yticks([.01,.1,1,10,100], [".01%",".1%","1%","10%","100%"])
    ax.set_ylim(.001,150)
    ax.set_xlabel("Consecutive starts in the same cluster")
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("How many streaks reach the next start?",loc="left",weight="bold",color=INK)
    fig.savefig(folder / "streaks.png",dpi=140,bbox_inches="tight")
    plt.close(fig)
    print("Complete streaks reaching steps 0–5", [int(full.extra.ge(k).sum()) for k in range(6)])
    same = d.topic.eq(d.groupby("sequence").topic.shift())
    print("First observed channel on repeats",int(d.loc[same,"first_observed_channel"].sum()),int(same.sum()))
    print("Training, validation, validation sessions",n,len(scores),len(by_session))
    print("Pooled",scores.drop(columns="session").mean())
    print("Equal session weights",by_session.mean())
    print("Five minus one, accuracy points",lo,hi)
    print("Five minus one, log loss",bootstrap(scores.session,scores.loss5-scores.loss1))


if __name__ == "__main__":
    draw(load_development())
