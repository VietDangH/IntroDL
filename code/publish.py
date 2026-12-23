"""Render the report data from a compact snapshot or a verified reproduction."""
import argparse
import csv
import math
from pathlib import Path
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from study import read, recipe, SEEDS, METHODS, CFG
from reproduction.config import LENGTHS

DOCS = Path(__file__).resolve().parents[1] / "docs"
LABELS = dict(sinusoidal="Sinusoidal", learned_absolute="Learned", grid="Learned grid",
              rope="RoPE", pi="RoPE + PI", ntk="RoPE + NTK")
COLORS = dict(sinusoidal="#ab471f", learned_absolute="#255c91", grid="#714990", rope="#00776e")


def from_run(root):
    from verify_results import export
    export(root)
    val, test = [read(root / split / "summary.json") for split in ("validation", "test")]
    out = recipe()
    out["matched"] = {x["split"]: {k: v["seeds"] for k,v in x["rows"].items()} for x in (val,test)}
    out["blocks"] = {k: v["seeds"] for k,v in test["blocks"].items()}
    out["test_change_ci"] = {k.split("/")[0]: v["vs256"]["pct_ci"]
                             for k,v in test["rows"].items() if k.endswith("/512")}
    out["effects"] = {m: {c: val["contrasts"][m+"/"+c[0]+"-"+c[1]] for c in ("BA","CB","DB","CD")}
                      for m in ("rope","sinusoidal")}
    out["history"] = {}
    n = CFG.validate_every
    for m in METHODS:
        for s in SEEDS:
            h = read(root/"runs"/f"{m}-seed{s}"/"history.json")
            out["history"][f"{s}/{m}"] = dict(
                train=[st.fmean(x["train_nll"] for x in h[i:i+n]) for i in range(0,len(h),n)],
                validation=[x["validation"]["mean_nll"] for x in h if "validation" in x],
                median_norm=st.median(x["gradient_norm"] for x in h),
                warm_clip=st.fmean(x["gradient_norm"]>out["clip"] for x in h[:CFG.warmup]),
                seconds=h[-1]["elapsed_seconds"])
    return out


def metrics(d, path):
    for k,v in recipe().items():
        if k!="source" and d[k]!=v:
            raise ValueError(f"Configuration mismatch: {k}")
    rows = []
    for split,protocol,data in [("validation","matched",d["matched"]["validation"]),
                                ("test","matched",d["matched"]["test"]),("test","blocks",d["blocks"])]:
        for m in (LABELS if protocol=="matched" else COLORS):
            for c in (LENGTHS if protocol=="matched" else (256,512)):
                if m=="learned_absolute" and c>256:
                    continue
                for seed,value in zip(SEEDS,data[f"{m}/{c}"],strict=True):
                    rows.append([split,protocol,m,seed,c,value,math.exp(value)])
    assert len(rows)==153
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["split","protocol","method_or_policy","seed","context","nll","perplexity"])
        w.writerows(rows)


def figures(d, folder):
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
    for name in ("matched","training"):
        fig,axes=plt.subplots(1,2,figsize=(7,2.95),sharey=True)
        matched = name=="matched"
        axes[0].set_ylabel("Perplexity" if matched else "NLL (nats per token)")
        for i,ax in enumerate(axes):
            split=("validation","test")[i] if matched else ("train","validation")[i]
            ax.set_title((("Validation","Held-out test") if matched else
                          ("Training · 256-update means","Validation · fixed targets"))[i],fontsize=10)
            ax.grid(axis="y",alpha=.25)
            ax.spines[["right","top"]].set_visible(False)
            for m,color in COLORS.items():
                if matched:
                    x=LENGTHS[:2] if m=="learned_absolute" else LENGTHS
                    data=np.array([d["matched"][split][f"{m}/{c}"] for c in x])
                    ax.set_xticks(LENGTHS)
                    ax.set_xlabel("Context length (tokens)")
                    transform=np.exp
                else:
                    if m=="grid":
                        continue
                    x=np.arange(CFG.validate_every,CFG.updates+1,CFG.validate_every)
                    data=np.array([d["history"][f"{s}/{m}"][split] for s in SEEDS]).T
                    ax.set_xticks([256,1024,2048,3072,4096])
                    ax.set_xlabel("Optimizer update")
                    transform=np.asarray
                ax.fill_between(x,transform(data.min(1)),transform(data.max(1)),color=color,alpha=.18)
                ax.plot(x,transform(data.mean(1)),{"sinusoidal":"o-","grid":"^--","rope":"D-",
                        "learned_absolute":"s-"}[m],color=color,label=LABELS[m],ms=3,lw=1.45)
        fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,frameon=False,loc="lower center")
        fig.tight_layout(rect=[0,.1,1,1])
        fig.savefig(folder/(name+".pdf"),bbox_inches="tight",metadata={"CreationDate":None})
        plt.close(fig)


def tables(d, folder):
    folder.mkdir(parents=True,exist_ok=True)
    def table(name,align,head,rows):
        content=[r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+align+r"@{}}\toprule",
                 head+r"\\\midrule",*[" & ".join(row)+r"\\" for row in rows],r"\bottomrule\end{tabular*}"]
        (folder/(name+".tex")).write_text("\n".join(content)+"\n",encoding="utf8")
    def interval(v,n):
        return "$["+r",\,".join(f"{a:.{n}f}" for a in v)+"]$"
    def signed(x):
        return "$%+.3f$"%x if abs(x)>.0005 else "0.000"
    def ppl(v):
        return f"{math.exp(st.fmean(v)):.2f}"
    rows=[]
    for m in METHODS:
        for s in SEEDS:
            h=d["history"][f"{s}/{m}"]
            y=h["validation"][-1]
            rows.append([LABELS[m],str(s),f"{y:.6f}",f"{math.exp(y):.3f}",f"{h['median_norm']:.3f}",
                         f"{100*h['warm_clip']:.2f}",f"{h['seconds']/60:.2f}"])
    table("monitor","lrrrrrr",r"Method & Seed & Val. NLL & Val. PPL & Median norm & Clipped (\%) & Minutes",rows)
    rows=[]
    for m in ("sinusoidal","rope"):
        for k in ("BA","CB","DB","CD"):
            e=d["effects"][m][k]
            ci=e["article_ci95"]
            rows.append([LABELS[m]+" $"+k[0]+"-"+k[1]+"$",*map(signed,e["seeds"]),signed(e["mean"]),
                         f"{e['sd']:.3f}",interval([0 if abs(x)<.0005 else x for x in ci],3)])
    table("ablation","lrrrrrr",r"Contrast & 17 & 29 & 43 & Mean & SD & 95\% interval",rows)
    for split,data in d["matched"].items():
        rows=[]
        for m,label in LABELS.items():
            for j,s in enumerate(SEEDS):
                nums=[data[f"{m}/{c}"][j] for c in LENGTHS if f"{m}/{c}" in data]
                cells=[f"{math.exp(x):.2f}" for x in nums]
                rows.append([label if j==0 else "",str(s),*cells]+
                            ([signed(nums[-1]-nums[1])] if len(nums)==4 else ["---"]*3))
        table(split+"seeds","lrrrrrr",r"Policy & Seed & 128 & 256 & 384 & 512 & $\Delta_{m,s}$",rows)
    for mode in ("test","blocks"):
        data=d["matched"]["test"] if mode=="test" else d["blocks"]
        rows=[]
        for m in (LABELS if mode=="test" else COLORS):
            cells=[ppl(data[f"{m}/{c}"]) if f"{m}/{c}" in data else "---"
                   for c in (LENGTHS if mode=="test" else [256,512])]
            if m=="learned_absolute":
                extra=["---"]*(2 if mode=="test" else 1)
            else:
                gap=st.fmean(data[m+"/512"])-st.fmean(data[m+"/256"])
                extra=["$%+.2f$"%(100*math.expm1(gap))]
                if mode=="test":
                    extra.append(interval(d["test_change_ci"][m],2))
            rows.append([LABELS[m],*cells,*extra])
        if mode=="test":
            table(mode,"lrrrrrr",r"Policy & 128 & 256 & 384 & 512 & $g_m$ (\%) & 95\% interval",rows)
        else:
            table(mode,"lrrr",r"Policy & 256 & 512 & $\Delta$\%",rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,help="Verified final-topic57 directory, else published snapshot")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    out=args.out or (args.run/"publication" if args.run else DOCS)
    if args.run and out.resolve()==DOCS.resolve():
        parser.error("Keep reproduction results separate from the published study")
    out.mkdir(parents=True,exist_ok=True)
    data=from_run(args.run) if args.run else read(DOCS/"measurements.json")
    metrics(data,out/"metrics.csv")
    figures(data,out/"tex/figures")
    tables(data,out/"tex/tables")
    for m in ("pi","ntk"):
        matched=data["matched"]["test"]
        gap=st.mean(matched[m+"/512"])-st.mean(matched["rope/256"])
        print(m,"512 vs native 256",gap,100*math.expm1(gap))


if __name__=="__main__":
    main()
