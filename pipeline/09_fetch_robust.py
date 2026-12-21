"""STEP 9 - data for the activity robustness checks (21 Dec 2026).

    nohup python3 -u 09_fetch_robust.py > robust_fetch.log 2>&1 &

  A. metallicity [M/H] (every DR4 [M/H] column found: GSP-Spec, GSP-Phot, ...) for every
     star in the activity comparison (hosts, astrometric hosts, controls with an index)
  B. an ALL-SKY set of bright stars (G < 9.5) with an activity index (+ [M/H]), so the
     bright RV hosts get look-alike controls
Resumable; 4 queries at a time; truncated results are split automatically.
Writes metallicity.csv and controls_bright_act.csv.
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async, split_on_timeout

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"
N_WORKERS = 4
G_BRIGHT = 9.5
N_SKY_RANGES = 400                      # all-sky bright set in 400 source_id ranges (~100 deg2 each)
GMAX, RUWE_MAX, PLX_SNR_MIN = 17.6, 1.4, 10
CELL, NCELLS = 2 ** 35, 12 * 4 ** 12
WANT = ["mh_gspspec", "mh_gspphot", "mh_espcs", "fem_gspspec", "flags_gspspec"]

g = pyvo.dal.TAPService(GAIA_TAP)
q = ("SELECT table_name, column_name FROM TAP_SCHEMA.columns WHERE column_name IN ("
     + ",".join(f"'{c}'" for c in WANT) + ")")
def _txt(x):
    return x.decode() if isinstance(x, bytes) else str(x)


cols = retry(lambda: tap_async(g, q, timeout=600), "column search")
cols = cols.assign(table_name=cols.table_name.map(_txt), column_name=cols.column_name.map(_txt))
cols = cols[cols.table_name.str.startswith("gaiadr4.")]
cols = cols[~cols.table_name.str.contains("supp|lite|_qc|test", regex=True)]
# prefer the astrophysical-parameters table, so a column also copied into gaia_source
# (e.g. mh_gspphot) is read from the same table as the others
cols = cols.assign(_o=~cols.table_name.str.contains("astrophysical_parameters")).sort_values(
    ["_o", "table_name"], kind="stable").drop(columns="_o")
emit("DR4 metallicity columns: " + "; ".join(f"{t}.{c}" for t, c in zip(cols.table_name, cols.column_name)))
if not len(cols[cols.column_name.astype(str).str.startswith("mh_")]):
    q2 = ("SELECT table_name, column_name FROM TAP_SCHEMA.columns WHERE table_name LIKE 'gaiadr4.%' "
          "AND (column_name LIKE 'mh%' OR column_name LIKE '%metal%')")
    alt = retry(lambda: tap_async(g, q2, timeout=600), "broad column search")
    emit("no standard [M/H] column found; candidates: " + "; ".join(
        f"{_txt(t)}.{_txt(c)}" for t, c in zip(alt.table_name, alt.column_name)))
    raise SystemExit("set WANT to the right names and rerun")
# one entry per column; if a column is in several tables keep the first (main) one
cols = cols.drop_duplicates("column_name")
TABLES = {t: list(cols.column_name[cols.table_name == t].astype(str)) for t in dict.fromkeys(cols.table_name)}
emit("using: " + "; ".join(f"{t}: {', '.join(c)}" for t, c in TABLES.items()))


def run_parallel(tasks, label):
    done = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for fu in as_completed([ex.submit(*t) for t in tasks]):
            fu.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                emit(f"  {label} {done}/{len(tasks)}")


# ---- A. [M/H] for the stars of the activity comparison ----
os.makedirs("mh_parts", exist_ok=True)
act = pd.read_csv("activity.csv", usecols=["source_id"])
ids = sorted(set(act.source_id.astype("int64")))
emit(f"A. [M/H] for {len(ids)} stars with an activity index")


def mh_chunk(i):
    svc = pyvo.dal.TAPService(GAIA_TAP)
    chunk = ",".join(map(str, ids[i:i + 500]))
    out = None
    for t, cl in TABLES.items():
        df = retry(lambda: tap_async(svc, f"SELECT source_id, {', '.join(cl)} FROM {t} "
                                          f"WHERE source_id IN ({chunk})", timeout=300), f"[M/H] chunk {i}")
        out = df if out is None else out.merge(df, on="source_id", how="outer")
    out.to_csv(f"mh_parts/chunk_{i}.csv", index=False)


run_parallel([(mh_chunk, i) for i in range(0, len(ids), 500)
              if not os.path.exists(f"mh_parts/chunk_{i}.csv")], "[M/H] chunk")
mh = pd.concat([pd.read_csv(f"mh_parts/chunk_{i}.csv") for i in range(0, len(ids), 500)],
               ignore_index=True).drop_duplicates("source_id")

# ---- B. all-sky bright controls with an activity index ----
os.makedirs("bright_act_parts", exist_ok=True)
JOINS, SEL_MH = [], []
for k, (t, cl) in enumerate(TABLES.items()):
    JOINS.append(f"LEFT OUTER JOIN {t} AS m{k} ON m{k}.source_id = g.source_id")
    SEL_MH += [f"m{k}.{c} AS {c}" for c in cl]
SELECT = (f"SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag AS gmag, g.bp_rp, g.parallax, "
          f"g.parallax_over_error AS plx_snr, g.ruwe, a.activityindex AS act, "
          f"a.activityindex_uncertainty AS act_err, a.activityindex_input AS act_input, "
          + ", ".join(SEL_MH) +
          f" FROM gaiadr4.gaia_source AS g JOIN gaiadr4.ap_emission AS a ON a.source_id = g.source_id "
          + " ".join(JOINS) + " WHERE {where}")
QUAL = (f"g.phot_g_mean_mag < {G_BRIGHT} AND g.parallax_over_error > {PLX_SNR_MIN} AND "
        f"g.ruwe < {RUWE_MAX} AND a.activityindex IS NOT NULL")
edges = np.linspace(0, NCELLS, N_SKY_RANGES + 1).astype(np.int64)
emit(f"B. all-sky bright set (G<{G_BRIGHT}) in {N_SKY_RANGES} sky ranges")


def bright_range(lo, hi):
    svc = pyvo.dal.TAPService(GAIA_TAP)

    def fetch(a, b):
        return tap_async(svc, SELECT.format(where=f"g.source_id >= {a * CELL} AND g.source_id < {b * CELL} "
                                                  f"AND {QUAL}"), timeout=300)
    df = retry(lambda: split_on_timeout(fetch, lo, hi, min_width=50), f"bright range {lo}")
    df.to_csv(f"bright_act_parts/range_{lo}.csv", index=False)


run_parallel([(bright_range, int(edges[k]), int(edges[k + 1])) for k in range(N_SKY_RANGES)
              if not os.path.exists(f"bright_act_parts/range_{int(edges[k])}.csv")], "bright range")
br = pd.concat([pd.read_csv(f"bright_act_parts/range_{int(edges[k])}.csv") for k in range(N_SKY_RANGES)],
               ignore_index=True).drop_duplicates("source_id").rename(columns={"gmag": "g"})
br["has_rot"], br["log_period"], br["log_amp"] = 0, np.nan, np.nan    # rotation not used here
br.to_csv("controls_bright_act.csv", index=False)
mh = pd.concat([mh, br[["source_id"] + [c for c in br.columns if c in sum(TABLES.values(), [])]]],
               ignore_index=True).drop_duplicates("source_id")
mh.to_csv("metallicity.csv", index=False)
for c in [c for c in mh.columns if c.startswith("mh_")]:
    emit(f"  {c}: {mh[c].notna().sum()} stars")
emit(f"controls_bright_act.csv: {len(br)} bright stars with an index; metallicity.csv: {len(mh)} stars")
emit("DONE")
