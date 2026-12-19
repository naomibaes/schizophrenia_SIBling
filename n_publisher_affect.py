"""Run python Publisher_affect.py after Publisher_coverage.py in the TDM project root.
The panel is fixed from coverage alone. No clinical words are removed.
"""
from pathlib import Path
from collections import Counter
import re
import numpy as np
import pandas as pd

root = Path("output")
out = root / "robustness_publisher"
audit = pd.read_csv(out / "publisher_coverage.csv", keep_default_na=False)
panel = set(audit.loc[audit.years_either == 41, "publisher"])
if len(panel) != 7:
    raise ValueError("Expected the seven publisher labels from the 1985-2025 coverage audit.")
coverage = pd.read_csv(out / "annual_coverage.csv").set_index(["form","year"])
ratings = next((p for p in (Path("../resources/warriner_rat.csv"),
                             Path("resources/warriner_rat.csv"),
                             Path("/home/ec2-user/SageMaker/resources/warriner_rat.csv"))
                if p.is_file()), None)
if ratings is None:
    raise FileNotFoundError("Cannot locate warriner_rat.csv")
w = pd.read_csv(ratings, usecols=["word","V.Mean.Sum","A.Mean.Sum"])
w["word"] = w.word.astype(str).str.lower()
valid = re.compile("[a-z]+").fullmatch

def context_counts(sentences, target):
    # Mirror 1_step2_get_cooccurrences.py: filter AFTER windowing.
    counts = Counter()
    for sentence in sentences:
        words = sentence.lower().split()
        for i, word in enumerate(words):
            if word == target:
                window = words[max(0,i-5):i] + words[i+1:i+6]
                counts.update(t for t in window if valid(t))
    return counts

def scores(counts):
    c = pd.DataFrame(list(counts.items()), columns=["word","count"])
    m = c.merge(w,on="word")
    n = int(m["count"].sum())
    if not n:
        raise ValueError("No rated context tokens")
    result = {"rated_n":n}
    for metric,col in [("valence","V.Mean.Sum"),("arousal","A.Mean.Sum")]:
        mean = (m["count"]*m[col]).sum()/n
        se = np.sqrt((m["count"]*(m[col]-mean)**2).sum()/n/n)
        if not (np.isfinite(mean) and np.isfinite(se) and se>0):
            raise ValueError("Check Warriner ratings or insufficient variation")
        result[metric] = mean
        result[metric+"_se"] = se
    return result

rows = []
for target in ["schizophrenia","schizophrenic"]:
    print("Checking original counts and scoring",target,flush=True)
    data = pd.read_csv(root / f"{target}_US_News_sentences_cleaned_lemmatized.csv",
                       usecols=["id","year","publisher","lemmatized_sent"],
                       dtype=str, keep_default_na=False)
    data["year"] = pd.to_numeric(data.year,errors="raise")
    data["publisher"] = data.publisher.str.split().str.join(" ")
    for year in range(1985,2026):
        d = data.loc[data.year==year]
        keep = d.publisher.isin(panel)
        sub = d.loc[keep]
        a = coverage.loc[(target,year)]
        if (len(d),len(sub),d.id.nunique(),sub.id.nunique()) != (a.rows,a.panel_rows,a.articles,a.panel_articles):
            raise ValueError(f"{target} {year}: sample differs from coverage audit")
        restricted = context_counts(sub.lemmatized_sent,target)
        full = restricted + context_counts(d.loc[~keep,"lemmatized_sent"],target)
        old = pd.read_csv(root/"cooccurrences_by_year"/target/f"{target}_{year}_cooccurrences.csv",
                          keep_default_na=False,dtype={"cooccurrence":str})
        original = old.groupby("cooccurrence")["count"].sum().to_dict()
        if dict(full) != original:
            raise ValueError(f"{target} {year}: reconstructed collocate counts differ from original. Stop before export.")
        for cond, sample, counts in [("baseline",d,full),("panel7",sub,restricted)]:
            rows.append(dict(target=target,year=year,condition=cond,
                             publishers=sample.publisher.nunique(),articles=sample.id.nunique(),
                             sentence_rows=len(sample), **scores(counts)))
result = pd.DataFrame(rows)
dest = out / "publisher_annual_indices.csv"
result.to_csv(dest,index=False)
print("All 82 original collocate count files matched.")
print(result.groupby(["target","condition"])[["articles","sentence_rows","rated_n"]].sum())
print("Export for R:",dest)
