from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path("output/cooccurrences_by_year")
forms = ["schizophrenia", "schizophrenic"]
years = range(1985, 2026)
paths = [(t, y, root/t/f"{t}_{y}_cooccurrences.csv") for t in forms for y in years]
missing = [str(p) for t,y,p in paths if not p.is_file()]
if missing:
    raise FileNotFoundError(f"{len(missing)} files missing. First: {missing[0]} in {Path.cwd()}")
ratings = next((p for p in [Path("../resources/warriner_rat.csv"),
    Path("resources/warriner_rat.csv"), Path("/home/ec2-user/SageMaker/resources/warriner_rat.csv")]
    if p.is_file()), None)
if ratings is None:
    raise FileNotFoundError("Set ratings to the path of warriner_rat.csv")
w = pd.read_csv(ratings, usecols=["word","V.Mean.Sum","A.Mean.Sum"])
w["word"] = w.word.astype(str).str.lower()
assert np.isfinite(w[["V.Mean.Sum","A.Mean.Sum"]]).all().all()
core = set("ailment clinical clinic cure diagnosis disease disorder ill illness medical medicine pathology prognosis sick sickness symptom treatment".split())
extra = {"bipolar","depression"}
cuts = {"baseline":set(), "path17":core, "path19":core|extra}
print("82 files found.", ratings, "Unrated exclusions:", (core|extra)-set(w.word))
# %%
rated = set(w.word)
rows, coverage = [], []
for t,y,p in paths:
    c = pd.read_csv(p, dtype={"cooccurrence":str})
    c["word"] = c.cooccurrence.astype(str).str.lower()
    assert c["count"].gt(0).all(), p
    counts = c.groupby("word")["count"].sum()
    m = c.merge(w,on="word")
    for word in sorted(core|extra):
        coverage.append([t,y,word,word in core,counts.get(word,0),word in rated])
    total = m["count"].sum()
    for label,cut in cuts.items():
        d = m[~m.word.isin(cut)]
        n = d["count"].sum()
        if n <= 0:
            raise ValueError((t,y,label,"No matches"))
        row = [t,y,label,total,n,100*(total-n)/total]
        for col in ["V.Mean.Sum","A.Mean.Sum"]:
            mean = (d["count"]*d[col]).sum()/n
            se = np.sqrt((d["count"]*(d[col]-mean)**2).sum()/n/n)
            row.extend([mean,se])
        rows.append(row)
a = pd.DataFrame(rows,columns="target year condition original_n retained_n removed_pct valence valence_se arousal arousal_se".split())
cov = pd.DataFrame(coverage,columns="target year word in_core count rated".split())
assert len(a)==246 and a[["valence_se","arousal_se"]].gt(0).all().all()
out = Path("output/robustness_pathologization")
out.mkdir(parents=True,exist_ok=True)
a.to_csv(out/"annual_indices.csv",index=False)
a.iloc[:,:6].to_csv(out/"exclusion_summary.csv",index=False)
cov.to_csv(out/"dictionary_coverage.csv",index=False)
print(a.groupby(["target","condition"]).removed_pct.agg(["min","mean","max"]))
print(cov[cov.word.isin(["disorder","bipolar","depression"])].groupby(["target","word"]).agg({"count":"sum","rated":"max"}))
# %%
fig,ax = plt.subplots(2,2,figsize=(11,6),sharex=True)
for i,t in enumerate(forms):
    for j,col in enumerate(["valence","arousal"]):
        for label in cuts:
            d = a[(a.target==t)&(a.condition==label)]
            ax[i,j].plot(d.year,d[col],label=label)
        ax[i,j].set_title(t+" — "+["Sentiment","Intensity"][j])
ax[0,0].legend()
fig.tight_layout()
fig.savefig(out/"trajectory_comparison.pdf")
plt.show()
print("For R, export only:",out/"annual_indices.csv")
