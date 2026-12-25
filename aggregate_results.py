#!/usr/bin/env python3
"""
aggregate_results.py -- one comparison table + exact McNemar vs a reference, on the SAME 140 requirements.
  python aggregate_results.py --results-dir baseline_results \
      --labels-xlsx resultados_ultimate.xlsx \
      --existing-vanguard ultimate_results.csv --reference vanguard_ft
All metrics here are AUTOMATIC (validator scores), applied identically to every variant:
  valid  = Is Valid (overall>=0.80 & (local|batfish) valid & coverage>=0.80, as in ultimate_validator.py)
  syntax = Syntax Score >= 0.80 ; format = Format Score >= 0.80
"""
import argparse, glob, os
import pandas as pd
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument("--results-dir", default="baseline_results")
ap.add_argument("--labels-xlsx", required=True)
ap.add_argument("--existing-vanguard", default=None, help="your finished ultimate_results.csv (reused as vanguard_ft)")
ap.add_argument("--reference", default="vanguard_ft")
a = ap.parse_args()

def key(r):   # middle field of 'ID<TAB>text<TAB>type' (original run) or plain text
    p = str(r).split("\t"); return (p[1] if len(p) > 1 else str(r)).strip()[:80]
keep = {key(r) for r in pd.read_excel(a.labels_xlsx)["Requirement"]}
frames = {}
for f in glob.glob(os.path.join(a.results_dir, "*.csv")):
    frames[os.path.splitext(os.path.basename(f))[0]] = pd.read_csv(f)
if a.existing_vanguard:
    d = pd.read_csv(a.existing_vanguard)
    d["Total_Time"] = d["Total Time"]; frames.setdefault("vanguard_ft", d)
rows, valid = [], {}
for name, d in frames.items():
    d = d.assign(K=d["Requirement"].map(key))
    d = d[d["K"].isin(keep)].drop_duplicates("K")
    v = d.set_index("K")["Is Valid"].astype(bool); valid[name] = v
    rows.append({"variant": name, "n": len(d),
                 "syntax_%": 100 * (d["Syntax Score"] >= .8).mean(), "format_%": 100 * (d["Format Score"] >= .8).mean(),
                 "coverage_%": 100 * (d["Coverage Score"] >= .8).mean(), "valid_%": 100 * v.mean(),
                 "mean_overall": d["Overall Score"].mean(), "mean_time_s": d["Total_Time"].mean()})
tab = pd.DataFrame(rows).sort_values("valid_%", ascending=False)
if a.reference in valid:
    ref = valid[a.reference]; p = {}
    for n, v in valid.items():
        if n == a.reference: continue
        j = pd.concat([ref, v], axis=1, join="inner").dropna(); j.columns = ["r", "b"]
        n10, n01 = int((j.r & ~j.b).sum()), int((~j.r & j.b).sum())
        p[n] = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    tab["McNemar_p_vs_" + a.reference] = tab["variant"].map(p)
pd.set_option("display.width", 200); print(tab.round(3).to_string(index=False))
tab.round(3).to_csv(os.path.join(a.results_dir, "comparison_table.csv"), index=False)
