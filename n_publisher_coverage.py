"""Run from the TDM project root. Diagnostic only. No raw text or IDs saved."""
from pathlib import Path
import pandas as pd

years = range(1985, 2026)
forms = ['schizophrenia', 'schizophrenic']
out = Path('output/robustness_publisher')
out.mkdir(parents=True, exist_ok=True)
frames = []
for form in forms:
    path = Path('output') / (form + '_US_News_sentences_cleaned_lemmatized.csv')
    d = pd.read_csv(path, usecols=['id','publisher','year','raw_sent'],
                    dtype=str, keep_default_na=False)
    y = pd.to_numeric(d.year, errors='coerce')
    if y.isna().any() or (y % 1 != 0).any():
        raise ValueError(f'Check invalid years in {path}')
    d['year'] = y.astype(int)
    d = d[d.year.isin(years)].copy()
    if d.empty or d.id.str.strip().eq('').any():
        raise ValueError(f'No eligible data or missing article IDs in {path}')
    d['publisher'] = d.publisher.str.split().str.join(' ')
    d.loc[d.publisher.str.lower().isin(['','nan','none','null','unknown','n/a']), 'publisher'] = None
    d['form'] = form
    frames.append(d)

both = pd.concat(frames, ignore_index=True)
# Publisher presence means at least one retained target article, not archive availability.
counts = both.groupby(['publisher','year']).id.nunique().unstack(fill_value=0)
counts = counts.reindex(columns=years, fill_value=0)
present = counts.gt(0)
panel = counts.index[present.all(axis=1)]
summary = pd.DataFrame({'years_either':present.sum(axis=1), 'article_years':counts.sum(axis=1)})
for f in forms:
    summary['years_'+f] = both[both.form==f].groupby('publisher').year.nunique()
summary = summary.fillna(0).astype(int).sort_values('article_years', ascending=False)
summary['in_panel'] = summary.index.isin(panel)
summary.to_csv(out/'publisher_coverage.csv')
print('Publisher labels:',len(summary),'| represented every year for either form:',len(panel))
print('Represented every year for BOTH forms:',int((summary[['years_'+f for f in forms]]==41).all(axis=1).sum()))
print('Largest publisher labels by article count (inspect for parent companies):')
print(summary.head(8).to_string())
print('Panel labels (first 12):', list(panel[:12]))

def pct(a,b):
    return round(100*a/b,2) if b else None

rows = []
for f, data in zip(forms+['either'], frames+[both]):
    keep = data[data.publisher.isin(panel)]
    prev = None
    for yr in years:
        a = data[data.year==yr]
        b = keep[keep.year==yr]
        # Count each article once even if it mentions both terms.
        n = a.id.nunique()
        m = b.id.nunique()
        freq = a.dropna(subset=['publisher']).groupby('publisher').id.nunique()
        share = freq/freq.sum() if len(freq) else freq
        # Total variation in shares of identified publishers, 0 to 100.
        shift = None
        if prev is not None and len(prev) and len(share):
            shift = round(50*share.sub(prev,fill_value=0).abs().sum(),2)
        prev = share
        rows.append(dict(form=f,year=yr,publishers=len(freq),articles=n,
            missing_pub_articles=a[a.publisher.isna()].id.nunique(),
            panel_publishers=b.publisher.nunique(),panel_articles=m,
            kept_pct=pct(m,n),rows=len(a),panel_rows=len(b),
            panel_unique=b.loc[b.raw_sent.str.strip().ne(''),'raw_sent'].nunique(),
            share_shift_pp=shift))
annual = pd.DataFrame(rows)
annual.to_csv(out/'annual_coverage.csv',index=False)
for f in forms:
    t = annual[annual.form==f]
    low = t[t.panel_unique<50].year.tolist()
    print(f,"| missing publisher article-years:",t.missing_pub_articles.sum(),
          "| articles retained (%):",pct(t.panel_articles.sum(),t.articles.sum()),
          "| sentence rows retained (%):",pct(t.panel_rows.sum(),t.rows.sum()))
    print("Minimum distinct panel sentences:", t.panel_unique.min(),
          "| years below 50:",len(low),low[:10])
    print("Largest annual publisher share shifts (year, percentage points):",
          list(t.dropna(subset=['share_shift_pp']).nlargest(3,'share_shift_pp')
               [['year','share_shift_pp']].itertuples(index=False,name=None)))
print(annual.loc[annual.year.between(2006,2011) & (annual.form!='either'),
      ['form','year','publishers','panel_publishers','kept_pct','panel_unique','share_shift_pp']].to_string(index=False))
print('Saved aggregate CSVs in',out)
