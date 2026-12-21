"""STEP 1 - download hosts and a random control pool; write hosts.csv, controls.csv.

Run in the BACKGROUND so a dropped SSH session cannot kill it:
    nohup python3 01_fetch.py > fetch.log 2>&1 &
    tail -n 5 fetch.log            # check progress (press Ctrl+C to leave tail, not the job)
If hosts.csv already exists, add --resume to skip the host download.

Retries automatically when the Gaia archive is overloaded (HTTP 503).
"""
import os
import sys
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async, tap_columns, pick, split_on_timeout

# ----------------------------- CONFIG --------------------------------------
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"
NEA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP"
SRC = "gaiadr4.gaia_source"
ROT = "gaiadr4.vari_rotation_modulation"
PERIOD_COL = None   # None = auto-detect (prefers best_rotation_period)
AMP_COL = None      # None = auto-detect (prefers mean_fit_amplitude)
N_PATCH = 200            # sky patches for the control pool (each query takes ~10 s)
PATCH_CELLS = 20_000     # HEALPix level-12 cells per patch (~1-3k stars each); raise for a bigger pool
PATCH_SEED = 2026
GMAX, RUWE_MAX, PLX_SNR_MIN = 17.6, 1.4, 10  # keep identical to hostvar_stats.CUTS
# ---------------------------------------------------------------------------

gaia = pyvo.dal.TAPService(GAIA_TAP)
nea = pyvo.dal.TAPService(NEA_TAP)

rot_cols = retry(lambda: tap_columns(gaia, ROT), "rotation-table columns")
PERIOD_COL = PERIOD_COL or pick(rot_cols, ["best_rotation_period", "rotation_period"],
                                [r"period"], "rotation period")
AMP_COL = AMP_COL or pick(rot_cols, ["mean_fit_amplitude", "a_fit", "amplitude", "a_perc"],
                          [r"amp"], "amplitude")
emit(f"using period column '{PERIOD_COL}', amplitude column '{AMP_COL}'")

SELECT = f"""
SELECT {{top}} g.source_id, g.ra, g.dec, g.phot_g_mean_mag AS gmag, g.bp_rp,
       g.parallax, g.parallax_over_error AS plx_snr, g.ruwe,
       r.{PERIOD_COL} AS period, r.{AMP_COL} AS amp
FROM {SRC} AS g
LEFT OUTER JOIN {ROT} AS r ON g.source_id = r.source_id
WHERE {{where}}
"""
QUALITY = (f"g.phot_g_mean_mag < {GMAX} AND g.ruwe < {RUWE_MAX} "
           f"AND g.parallax_over_error > {PLX_SNR_MIN}")


def tidy(df):
    df = df.rename(columns={"gmag": "g"}).drop_duplicates("source_id")
    df["has_rot"] = (df.period.notna() & np.isfinite(df.period)).astype(int)
    amp = pd.to_numeric(df.amp, errors="coerce")
    per = pd.to_numeric(df.period, errors="coerce")
    df["log_amp"] = np.where((df.has_rot == 1) & (amp > 0), np.log10(amp.where(amp > 0)), np.nan)
    df["log_period"] = np.where((df.has_rot == 1) & (per > 0), np.log10(per.where(per > 0)), np.nan)
    return df.drop(columns=["period", "amp"])


# ---- 1. planet hosts from the NASA Exoplanet Archive ------------------------
if "--resume" in sys.argv and os.path.exists("hosts.csv"):
    emit("--resume: using existing hosts.csv")
    hosts = pd.read_csv("hosts.csv")
else:
    q = ("SELECT hostname, gaia_dr4_id, gaia_dr3_id, discoverymethod, pl_bmasse, pl_rade, pl_orbper "
         "FROM pscomppars")
    nea_df = retry(lambda: nea.search(q).to_table().to_pandas(), "NASA archive query")
    d4 = nea_df.gaia_dr4_id.astype(str).str.extract(r"(\d{10,})")[0]
    d3 = nea_df.gaia_dr3_id.astype(str).str.extract(r"(\d{10,})")[0]
    nea_df["source_id"] = d4.fillna(d3)   # prefer the DR4 id, fall back to DR3
    emit(f"NASA rows: {len(nea_df)}; with DR4 id {d4.notna().sum()}, "
         f"DR3-only {(d4.isna() & d3.notna()).sum()}, no Gaia id {nea_df.source_id.isna().sum()}")
    nea_df = nea_df.dropna(subset=["source_id"])
    nea_df["source_id"] = nea_df.source_id.astype("int64")
    nea_df["giant"] = ((nea_df.pl_bmasse > 100) | (nea_df.pl_rade > 8)).astype(int)
    nea_df["hot_jup"] = ((nea_df.giant == 1) & (nea_df.pl_orbper < 10)).astype(int)
    host = (nea_df.groupby("source_id")
            .agg(giant=("giant", "max"), hot_jup=("hot_jup", "max"),
                 method=("discoverymethod", "first"),
                 minP=("pl_orbper", "min"), maxM=("pl_bmasse", "max"))
            .reset_index())
    host["log_minP"] = np.log10(host.minP.where(host.minP > 0))
    host["log_maxM"] = np.log10(host.maxM.where(host.maxM > 0))
    host["method_group"] = np.where(host.method.str.contains("Transit", na=False), "Transit",
                             np.where(host.method.str.contains("Radial", na=False), "RV", "Other"))
    emit(f"unique hosts with a Gaia id: {len(host)}")

    # ---- 2. Gaia DR4 rows for those hosts (chunks of 500 ids) ---------------
    parts, ids = [], host.source_id.tolist()
    nchunk = -(-len(ids) // 500)
    for i in range(0, len(ids), 500):
        chunk = ",".join(map(str, ids[i:i + 500]))
        adql = SELECT.format(top="", where=f"g.source_id IN ({chunk}) AND {QUALITY}")
        parts.append(retry(lambda: tap_async(gaia, adql), f"hosts chunk {i // 500 + 1}/{nchunk}"))
        emit(f"  hosts chunk {i // 500 + 1}/{nchunk} done")
    hosts = tidy(pd.concat(parts, ignore_index=True))
    hosts = hosts.merge(host[["source_id", "giant", "hot_jup", "method_group", "log_minP", "log_maxM"]],
                        on="source_id", how="left")
    emit(f"hosts surviving DR4 match + quality cuts: {len(hosts)} of {len(host)}; "
         f"with a rotation entry: {int(hosts.has_rot.sum())}")
    if len(hosts) < 0.5 * len(host):
        emit("WARNING: <50% matched - many ids may differ between DR3 and DR4; "
             "cross-match by position instead before trusting results.")
    hosts.to_csv("hosts.csv", index=False)
    emit("wrote hosts.csv")

# ---- 3. random control pool from sky patches selected by source_id ---------
# source_id = HEALPix level-12 index * 2^35 + n, so a source_id range is a sky patch
# that the archive can search quickly (random_index cuts were too slow: 60 s limit).
# Patch starts are stratified-random over the whole sky, so the pool covers all
# directions; matching on G, BP-RP, M_G and |sin b| is local anyway.
CELL = 2 ** 35                    # source_id units per level-12 cell
NCELLS = 12 * 4 ** 12             # level-12 cells on the sky
os.makedirs("ctrl_sid", exist_ok=True)
rng = np.random.default_rng(PATCH_SEED)
stride = NCELLS // N_PATCH
starts = [k * stride + int(rng.integers(0, stride - PATCH_CELLS)) for k in range(N_PATCH)]


def fetch_range(lo, hi):          # lo, hi in cells
    where = (f"g.source_id >= {lo * CELL} AND g.source_id < {hi * CELL} AND {QUALITY}")
    return tap_async(gaia, SELECT.format(top="", where=where), timeout=300)


emit(f"requesting control pool: {N_PATCH} sky patches (~10-20 s each)...")
parts = []
for k, c0 in enumerate(starts):
    path = f"ctrl_sid/patch_{c0}.csv"
    if os.path.exists(path):
        parts.append(pd.read_csv(path))
        continue
    df = retry(lambda: split_on_timeout(fetch_range, c0, c0 + PATCH_CELLS, min_width=1000),
               f"controls patch {k + 1}")
    df.to_csv(path, index=False)
    parts.append(df)
    emit(f"  patch {k + 1}/{N_PATCH}: {len(df)} rows (total so far {sum(map(len, parts))})")
controls = tidy(pd.concat(parts, ignore_index=True))
controls = controls[~controls.source_id.isin(hosts.source_id)]
emit(f"control pool: {len(controls)} stars, rotation-detection fraction {controls.has_rot.mean():.3f}")
controls.to_csv("controls.csv", index=False)
emit("DONE: wrote hosts.csv and controls.csv")
