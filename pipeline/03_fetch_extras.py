"""STEP 3 - extra data for the v3 plan.  Run AFTER 01_fetch.py, in the background:

    nohup python3 03_fetch_extras.py > extras.log 2>&1 &
    tail -n 5 extras.log

Every part is resumable: rerun the same command after any failure and finished
pieces are skipped.  Writes:
  host_methods.csv     all discovery methods of each host's planets (NASA archive)
  astro_cands_raw.csv  the DR4 exoplanet-candidate table as published
  astro_hosts.csv      those candidates' host stars, same columns as hosts.csv
                       (fetched WITHOUT the RUWE cut: an astrometric planet raises RUWE)
  controls_bright.csv  extra control stars with G < 11 from a wider sky area, so that
                       bright hosts (RV, astrometric) get enough look-alikes
  rot_tiers.csv        Gold / Silver / Bronze tier of every rotation entry we use
"""
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async, tap_columns, split_on_timeout
from hostvar_stats import tier_authors

# ----------------------------- CONFIG --------------------------------------
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"
NEA_TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP"
SRC = "gaiadr4.gaia_source"
ROT = "gaiadr4.vari_rotation_modulation"
PERIOD_COL, AMP_COL = "best_rotation_period", "mean_fit_amplitude"   # found by 01_fetch.py
SEG_COL = None            # None = auto-detect the per-segment period column
CAND_TABLE = None         # None = auto-detect the DR4 exoplanet-candidate table
GMAX, RUWE_MAX, PLX_SNR_MIN = 17.6, 1.4, 10   # identical to 01_fetch.py
BRIGHT_G = 11.0           # bright control supplement: G below this
N_BRIGHT_PATCH, BRIGHT_PATCH_CELLS, BRIGHT_SEED = 100, 200_000, 7   # ~10% of the sky
CELL, NCELLS = 2 ** 35, 12 * 4 ** 12
# ---------------------------------------------------------------------------

gaia = pyvo.dal.TAPService(GAIA_TAP)
nea = pyvo.dal.TAPService(NEA_TAP)

SELECT = f"""
SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag AS gmag, g.bp_rp,
       g.parallax, g.parallax_over_error AS plx_snr, g.ruwe,
       r.{PERIOD_COL} AS period, r.{AMP_COL} AS amp
FROM {SRC} AS g
LEFT OUTER JOIN {ROT} AS r ON g.source_id = r.source_id
WHERE {{where}}
"""
Q_NORUWE = f"g.phot_g_mean_mag < {GMAX} AND g.parallax_over_error > {PLX_SNR_MIN}"
QUALITY = f"{Q_NORUWE} AND g.ruwe < {RUWE_MAX}"


def tidy(df):
    df = df.rename(columns={"gmag": "g"}).drop_duplicates("source_id")
    df["has_rot"] = (df.period.notna() & np.isfinite(df.period)).astype(int)
    amp = pd.to_numeric(df.amp, errors="coerce")
    per = pd.to_numeric(df.period, errors="coerce")
    df["log_amp"] = np.where((df.has_rot == 1) & (amp > 0), np.log10(amp.where(amp > 0)), np.nan)
    df["log_period"] = np.where((df.has_rot == 1) & (per > 0), np.log10(per.where(per > 0)), np.nan)
    return df.drop(columns=["period", "amp"])


def gaia_ids(df):
    d4 = df.gaia_dr4_id.astype(str).str.extract(r"(\d{10,})")[0]
    d3 = df.gaia_dr3_id.astype(str).str.extract(r"(\d{10,})")[0]
    return d4.fillna(d3)


def by_ids(ids, where_extra, what, size=500):
    parts, ids = [], [int(i) for i in ids]
    n = -(-len(ids) // size)
    for i in range(0, len(ids), size):
        chunk = ",".join(map(str, ids[i:i + size]))
        adql = SELECT.format(where=f"g.source_id IN ({chunk}) AND {where_extra}")
        parts.append(retry(lambda: tap_async(gaia, adql), f"{what} chunk {i // size + 1}/{n}"))
    return tidy(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame()


def _cell(v):
    if v is None or v is np.ma.masked:
        return None
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, (str, int, float, np.integer, np.floating)):
        return v
    try:
        return "|".join(str(x.decode() if isinstance(x, bytes) else x) for x in np.ravel(v))
    except Exception:  # noqa: BLE001
        return str(v)


def scalar_frame(t):
    """astropy Table -> DataFrame; numeric columns as numbers, text and array
    columns as text (arrays joined with '|')."""
    out = {}
    for c in t.colnames:
        col = t[c]
        if col.ndim == 1 and col.dtype.kind in "fiub":
            out[c] = np.ma.filled(np.ma.asarray(col, dtype=float), np.nan) if col.dtype.kind == "f" \
                else [_cell(v) for v in col]
        else:
            out[c] = [_cell(v) for v in col]
    return pd.DataFrame(out)


hosts = pd.read_csv("hosts.csv")
controls = pd.read_csv("controls.csv", usecols=["source_id", "has_rot"])

# ---- A. every discovery method per host ----------------------------------
if os.path.exists("host_methods.csv"):
    emit("A. host_methods.csv exists, skipping")
else:
    q = "SELECT pl_name, hostname, gaia_dr4_id, gaia_dr3_id, discoverymethod FROM pscomppars"
    df = retry(lambda: nea.search(q).to_table().to_pandas(), "NASA archive query")
    df["source_id"] = gaia_ids(df)
    df = df.dropna(subset=["source_id"])
    df["source_id"] = df.source_id.astype("int64")
    m = df.discoverymethod.fillna("")
    for flag, pat in [("has_transit", "Transit"), ("has_rv", "Radial"),
                      ("has_astrometry", "Astrometry"), ("has_imaging", "Imaging"),
                      ("has_microlensing", "Microlensing")]:
        df[flag] = m.str.contains(pat).astype(int)
    out = (df.groupby("source_id")
           .agg(n_planets=("pl_name", "count"),
                methods=("discoverymethod", lambda s: ";".join(sorted(set(s.dropna())))),
                has_transit=("has_transit", "max"), has_rv=("has_rv", "max"),
                has_astrometry=("has_astrometry", "max"), has_imaging=("has_imaging", "max"),
                has_microlensing=("has_microlensing", "max"))
           .reset_index())
    out.to_csv("host_methods.csv", index=False)
    emit(f"A. host_methods.csv: {len(out)} hosts; transit {out.has_transit.sum()}, "
         f"RV {out.has_rv.sum()}, astrometry {out.has_astrometry.sum()}, imaging {out.has_imaging.sum()}")

# ---- B. DR4 astrometric planet candidates and their host stars ----------
astro_ids = []
if os.path.exists("astro_hosts.csv"):
    emit("B. astro_hosts.csv exists, skipping")
    astro_ids = pd.read_csv("astro_hosts.csv", usecols=["source_id"]).source_id.tolist()
else:
    tab = CAND_TABLE
    if tab is None:
        q = ("SELECT table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE '%exoplanet%' "
             "OR table_name LIKE '%planet%'")
        names = [str(x) for x in retry(lambda: tap_async(gaia, q, timeout=600),
                                       "table list").table_name]
        emit("B. planet-related tables in the archive: " + ", ".join(names))
        cand = [n for n in names if "dr4" in n.lower() and "exoplanet_candidate" in n.lower()]
        tab = cand[0] if len(cand) == 1 else None
    if tab is None:
        emit("B. could not identify the DR4 exoplanet-candidate table automatically.")
        emit("   Set CAND_TABLE in CONFIG to one of the names above and rerun. Skipping B.")
    else:
        emit(f"B. using candidate table {tab}")
        t = retry(lambda: tap_async(gaia, f"SELECT * FROM {tab}", timeout=900, raw=True),
                  "candidate table")
        raw = scalar_frame(t)
        raw.to_csv("astro_cands_raw.csv", index=False)
        emit(f"   {len(raw)} rows; columns: {', '.join(raw.columns)[:600]}")
        sid = "source_id" if "source_id" in raw else next(
            (c for c in raw.columns if re.search(r"source_id", c, re.I)), None)
        if sid is None:
            emit("   no source_id column found; cannot build astro_hosts.csv")
        else:
            astro_ids = sorted(set(pd.to_numeric(raw[sid], errors="coerce").dropna().astype("int64")))
            ah = by_ids(astro_ids, Q_NORUWE, "astrometric hosts")
            ah.to_csv("astro_hosts.csv", index=False)
            emit(f"   astro_hosts.csv: {len(ah)} of {len(astro_ids)} candidate hosts pass "
                 f"G<{GMAX}, plx/err>{PLX_SNR_MIN}; RUWE<{RUWE_MAX}: {(ah.ruwe < RUWE_MAX).sum()}; "
                 f"with rotation entry: {int(ah.has_rot.sum())}")

# ---- C. bright control supplement --------------------------------------
os.makedirs("ctrl_bright", exist_ok=True)
if os.path.exists("controls_bright.csv"):
    emit("C. controls_bright.csv exists, skipping")
else:
    rng = np.random.default_rng(BRIGHT_SEED)
    stride = NCELLS // N_BRIGHT_PATCH
    starts = [k * stride + int(rng.integers(0, stride - BRIGHT_PATCH_CELLS))
              for k in range(N_BRIGHT_PATCH)]
    WHERE_B = f"{QUALITY} AND g.phot_g_mean_mag < {BRIGHT_G}"

    def fetch_b(lo, hi):
        w = f"g.source_id >= {lo * CELL} AND g.source_id < {hi * CELL} AND {WHERE_B}"
        return tap_async(gaia, SELECT.format(where=w), timeout=300)

    parts = []
    for k, c0 in enumerate(starts):
        path = f"ctrl_bright/patch_{c0}.csv"
        if os.path.exists(path):
            parts.append(pd.read_csv(path))
            continue
        df = retry(lambda: split_on_timeout(fetch_b, c0, c0 + BRIGHT_PATCH_CELLS, min_width=2000),
                   f"bright patch {k + 1}")
        df.to_csv(path, index=False)
        parts.append(df)
        emit(f"  C. bright patch {k + 1}/{N_BRIGHT_PATCH}: {len(df)} rows "
             f"(total {sum(map(len, parts))})")
    cb = tidy(pd.concat(parts, ignore_index=True))
    cb = cb[~cb.source_id.isin(hosts.source_id) & ~cb.source_id.isin(astro_ids)]
    cb.to_csv("controls_bright.csv", index=False)
    emit(f"C. controls_bright.csv: {len(cb)} stars with G<{BRIGHT_G}")

# ---- D. Gold / Silver / Bronze tiers for every rotation entry we use ------
# exactly the authors' reconstruction (their query_rotational_modulation_basic.sql
# and scripts/classify_quality_samples.py): needs only three numbers per star
TIER_DIR = "rot_parts4"    # v3.7: truncation-safe re-download (rot_parts3 had 14 truncated ranges)
N_WORKERS = 4
os.makedirs(TIER_DIR, exist_ok=True)
emit("D. tiers from best_rotation_period, num_valid_segments and the full-series period (authors' rule)")
PTS = ("array_element(r.segments_rotation_period, "
       "array_length(r.segments_rotation_period, 1))")


def tiers_query(where, svc=None):
    t = tap_async(svc or gaia, f"SELECT r.source_id, r.best_rotation_period AS p, r.num_valid_segments AS nv, "
                  f"{PTS} AS pts FROM {ROT} AS r WHERE {where}", timeout=300)
    return pd.DataFrame({"source_id": t.source_id.astype("int64"), "best": t.p, "pts": t.pts,
                         "nv": t.nv, "tier": tier_authors(t.p, t.pts, t.nv)})


need = set(controls.source_id[controls.has_rot == 1])
if os.path.exists("controls_bright.csv"):
    cb = pd.read_csv("controls_bright.csv", usecols=["source_id", "has_rot"])
    need |= set(cb.source_id[cb.has_rot == 1])
small = set(hosts.source_id[hosts.has_rot == 1])
if os.path.exists("astro_hosts.csv"):
    ah = pd.read_csv("astro_hosts.csv", usecols=["source_id", "has_rot"])
    small |= set(ah.source_id[ah.has_rot == 1])
need -= small

# controls come in sky patches: query each patch as one source_id range
cells = np.sort(np.array(sorted(need), dtype="int64") // CELL)
breaks = np.flatnonzero(np.diff(cells) > 30_000) + 1   # patches are ~1e6 cells apart
groups = np.split(cells, breaks) if len(cells) else []
todo = [(int(g[0]), int(g[-1]) + 1) for g in groups if not os.path.exists(f"{TIER_DIR}/range_{int(g[0])}.csv")]
emit(f"D. {len(groups)} tier ranges, {len(todo)} to fetch, {N_WORKERS} at a time")


def one_range(lo, hi):
    svc = pyvo.dal.TAPService(GAIA_TAP)            # one client per thread
    df = retry(lambda: split_on_timeout(
        lambda a, b: tiers_query(f"r.source_id >= {a * CELL} AND r.source_id < {b * CELL}", svc),
        lo, hi, min_width=50), f"tier range {lo}")
    df = df[df.source_id.isin(need)]
    df.to_csv(f"{TIER_DIR}/range_{lo}.csv", index=False)
    return len(df)


done = 0
with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
    for fu in as_completed([ex.submit(one_range, lo, hi) for lo, hi in todo]):
        fu.result()
        done += 1
        if done % 20 == 0 or done == len(todo):
            emit(f"  D. tier range {done}/{len(todo)}")
parts = [pd.read_csv(f"{TIER_DIR}/range_{int(g[0])}.csv") for g in groups]
# hosts (scattered over the sky): by id lists
ids = sorted(small)
for i in range(0, len(ids), 500):
    path = f"{TIER_DIR}/hosts_{i}.csv"
    if os.path.exists(path):
        parts.append(pd.read_csv(path))
        continue
    chunk = ",".join(map(str, ids[i:i + 500]))
    df = retry(lambda: tiers_query(f"r.source_id IN ({chunk})"), f"host tiers {i // 500 + 1}")
    df.to_csv(path, index=False)
    parts.append(df)
tiers = pd.concat(parts, ignore_index=True).drop_duplicates("source_id")
tiers.to_csv("rot_tiers.csv", index=False)
frac = tiers[tiers.tier != "NoPeriod"].tier.value_counts(normalize=True).round(3).to_dict()
missing = len((need | small) - set(tiers.source_id))
emit(f"D. rows without a rotation period (cycle/RV-only): {(tiers.tier == 'NoPeriod').sum()}")
emit(f"D. rot_tiers.csv: {len(tiers)} stars; tier fractions {frac}; "
     f"rotation entries without a tier: {missing}")
emit("   (whole DR4 catalogue for comparison: Gold 0.44, Silver 0.23, Bronze 0.33)")
emit("DONE: extras complete")
