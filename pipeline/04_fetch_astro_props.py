"""STEP 4 - planet probability and companion mass for the DR4 astrometric candidates.
Run after 03_fetch_extras.py (needs astro_cands_raw.csv):

    nohup python3 04_fetch_astro_props.py > props.log 2>&1 &

Finds the archive table that holds exoplanet_candidate_hrd_proba (Sect. 2.1 of the
DR4 Exoplanet Candidate Catalogue paper) and writes astro_props.csv with the
probabilities and the companion-mass interval for every candidate star.
"""
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async

g = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")
WANT = ["exoplanet_candidate_hrd_proba", "lowmass_candidate_hrd_proba", "m2_lower", "m2_upper"]

q = ("SELECT table_name, column_name FROM TAP_SCHEMA.columns WHERE column_name IN ("
     + ",".join(f"'{c}'" for c in WANT) + ")")
cols = retry(lambda: tap_async(g, q, timeout=600), "column search")
cols = cols[cols.table_name.astype(str).str.contains("dr4")]
emit("tables holding these columns: " + "; ".join(
    f"{t}: {', '.join(sorted(cols.column_name[cols.table_name == t].astype(str)))}"
    for t in sorted(set(cols.table_name.astype(str)))))
has_p = cols[cols.column_name == WANT[0]].table_name.astype(str)
if not len(has_p):
    emit("no DR4 table has exoplanet_candidate_hrd_proba; nothing to do")
    raise SystemExit(1)
tab = sorted(has_p, key=lambda t: (-(cols.table_name == t).sum(), len(t)))[0]
present = sorted(set(cols.column_name[cols.table_name == tab].astype(str)))
emit(f"using {tab} ({', '.join(present)})")

ids = sorted(set(pd.read_csv("astro_cands_raw.csv").source_id.astype("int64")))
parts = []
for i in range(0, len(ids), 500):
    chunk = ",".join(map(str, ids[i:i + 500]))
    adql = f"SELECT source_id, {', '.join(present)} FROM {tab} WHERE source_id IN ({chunk})"
    parts.append(retry(lambda: tap_async(g, adql, timeout=600), f"props chunk {i // 500 + 1}"))
df = pd.concat(parts, ignore_index=True)
# a star can have several solutions: keep its highest planet probability
df = df.sort_values(WANT[0], ascending=False).drop_duplicates("source_id")
df.to_csv("astro_props.csv", index=False)
p = pd.to_numeric(df[WANT[0]], errors="coerce")
emit(f"astro_props.csv: {len(df)} stars; P_exo>0.5: {(p > 0.5).sum()}, P_exo>0.9: {(p > 0.9).sum()}")
