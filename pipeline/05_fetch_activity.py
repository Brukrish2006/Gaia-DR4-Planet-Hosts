"""STEP 5 - Gaia DR4 chromospheric activity index (Ca II IRT, from the RVS spectra)
for hosts, astrometric-candidate hosts and bright control stars.  Resumable:

    nohup python3 -u 05_fetch_activity.py > activity_fetch.log 2>&1 &

The index exists only for bright stars (G < ~13), so only controls with G < 13.2
are requested.  Writes activity.csv (source_id, act, act_err).
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async, split_on_timeout

G_LIMIT = 13.2
CELL = 2 ** 35
N_WORKERS = 4             # simultaneous archive queries
PARTS = "act_parts3"      # v3.7: truncation-safe re-download (act_parts2 may hold truncated ranges)
g = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")

# ---- the activity index (checked 21 Dec 2026 in TAP_SCHEMA.columns of gaiadr4.ap_emission):
# activityindex = "Chromospheric activity index from ESP-CS, measured on the calcium triplet
# using RVS spectra" (nm); activityindex_uncertainty its error.  The *_t1/t2/t3_* columns are
# single-line or alternative-input versions; activityindex_input is a text column (source of
# the input stellar parameters), kept for checks.
TAB, COL, ERR = "gaiadr4.ap_emission", "activityindex", "activityindex_uncertainty"
SEL = f"source_id, {COL} AS act, {ERR} AS act_err, activityindex_input AS act_input"
emit(f"using {TAB}.{COL} with error {ERR}")

# ---- which stars ----
hosts = pd.read_csv("hosts.csv", usecols=["source_id"])
astro = pd.read_csv("astro_hosts.csv", usecols=["source_id"]) if os.path.exists("astro_hosts.csv") else hosts[:0]
ctrl = pd.concat([pd.read_csv(f, usecols=["source_id", "g"]) for f in ("controls.csv", "controls_bright.csv")
                  if os.path.exists(f)]).drop_duplicates("source_id")
ctrl = ctrl[ctrl.g < G_LIMIT]
small = sorted(set(hosts.source_id) | set(astro.source_id))
need = set(ctrl.source_id) - set(small)
emit(f"requesting the index for {len(small)} host stars and {len(need)} controls with G<{G_LIMIT}")

os.makedirs(PARTS, exist_ok=True)
parts = []
for i in range(0, len(small), 500):
    path = f"{PARTS}/hosts_{i}.csv"
    if os.path.exists(path):
        parts.append(pd.read_csv(path))
        continue
    q = f"SELECT {SEL} FROM {TAB} WHERE source_id IN ({','.join(map(str, small[i:i + 500]))})"
    df = retry(lambda: tap_async(g, q, timeout=300), f"host chunk {i // 500 + 1}")
    df.to_csv(path, index=False)
    parts.append(df)
emit(f"  hosts done ({sum(map(len, parts))} rows)")

cells = np.sort(np.array(sorted(need), dtype="int64") // CELL)
groups = np.split(cells, np.flatnonzero(np.diff(cells) > 30_000) + 1) if len(cells) else []
todo = [(int(gc[0]), int(gc[-1]) + 1) for gc in groups
        if not os.path.exists(f"{PARTS}/range_{int(gc[0])}.csv")]
emit(f"  {len(groups)} control ranges, {len(todo)} to fetch, {N_WORKERS} at a time")


def one(lo, hi):
    svc = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")   # one client per thread

    def fetch(a, b):
        return tap_async(svc, f"SELECT {SEL} FROM {TAB} WHERE source_id >= {a * CELL} AND "
                              f"source_id < {b * CELL} AND {COL} IS NOT NULL", timeout=300)
    df = retry(lambda: split_on_timeout(fetch, lo, hi, min_width=50), f"control range {lo}")
    df = df[df.source_id.isin(need)]
    df.to_csv(f"{PARTS}/range_{lo}.csv", index=False)
    return len(df)


done = 0
with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
    futs = [ex.submit(one, lo, hi) for lo, hi in todo]
    for fu in as_completed(futs):
        fu.result()
        done += 1
        if done % 20 == 0 or done == len(todo):
            emit(f"  control range {done}/{len(todo)}")
parts += [pd.read_csv(f"{PARTS}/range_{int(gc[0])}.csv") for gc in groups]

act = pd.concat(parts, ignore_index=True).drop_duplicates("source_id")
act = act[np.isfinite(pd.to_numeric(act.act, errors="coerce"))]
act.to_csv("activity.csv", index=False)
emit(f"activity.csv: {len(act)} stars with an index; hosts {act.source_id.isin(hosts.source_id).sum()}, "
     f"astrometric {act.source_id.isin(astro.source_id).sum()}, controls {act.source_id.isin(need).sum()}")
emit("DONE")
