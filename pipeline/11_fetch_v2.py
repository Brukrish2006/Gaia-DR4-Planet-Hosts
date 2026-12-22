"""STEP 11 (v2) - data for docs/PLAN_v2.md.  Run after the v1 steps (needs
astro_cands_raw.csv, astro_hosts.csv, activity.csv; controls_bright_act.csv if present):

    nohup python3 -u 11_fetch_v2.py > fetch_v2.log 2>&1 &

  0. SCHEMA  finds the DR4 two-body orbit table and the NSS masses table through
             TAP_SCHEMA and saves the units and descriptions of their columns and of the
             activity table (v2_schema.csv): step 0a and 0d of the plan read them.
  A. CANDIDATE HOSTS  orbit rows (solution type, period, significance) and mass rows
             (m1, m2 bounds, flux ratio, P_exo, P_low) for every DR4 exoplanet-candidate host
  B. ALL ASTROMETRIC ORBITS  every two-body solution around an FGK star (0.55 <= BP-RP <=
             1.60) with G < 13.2, parallax/error > 10 and an activity index, with its
             gaia_source columns, activity index and [M/H]; then their mass rows
  C. R'_IRT  only if the activity table has a photosphere-corrected index (plan step 0d):
             that column for every star with an activity index (pool and hosts)

Resumable (finished pieces are skipped); 4 queries at a time; truncated results are split.
Writes v2_schema.csv, v2_fetch_config.json, v2_cand_orbits.csv, v2_cand_masses.csv,
v2_orbits.csv, v2_orbit_masses.csv and, if 0d finds a column, v2_rprime.csv.
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async, split_on_timeout

# ----------------------------- CONFIG --------------------------------------
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"
ORBIT_TABLE = None        # None = auto (expected gaiadr4.nss_two_body_orbit)
MASS_TABLE = None         # None = auto (expected gaiadr4.nss_masses)
ACT_TABLE = "gaiadr4.ap_emission"
RPRIME_COL = None         # None = auto (plan step 0d); "" = do not look for one
G_LIMIT, BPRP_MIN, BPRP_MAX, PLX_SNR_MIN = 13.2, 0.55, 1.60, 10
N_RANGES, N_WORKERS, CHUNK = 400, 4, 500
CELL, NCELLS = 2 ** 35, 12 * 4 ** 12
PARTS = "v2_parts"
# ---------------------------------------------------------------------------

MASS_WANT = ["solution_id", "combination_method", "m1", "m1_lower", "m1_upper", "m2", "m2_lower",
             "m2_upper", "fluxratio", "fluxratio_lower", "fluxratio_upper",
             "exoplanet_candidate_hrd_proba", "lowmass_candidate_hrd_proba"]
MH_WANT = ["mh_gspspec", "mh_gspphot"]

g = pyvo.dal.TAPService(GAIA_TAP)
os.makedirs(PARTS, exist_ok=True)


def _txt(x):
    return x.decode() if isinstance(x, bytes) else str(x)


def q_schema(where):
    df = retry(lambda: tap_async(g, "SELECT table_name, column_name, unit, description "
                                    f"FROM TAP_SCHEMA.columns WHERE {where}", timeout=600), "schema query")
    for c in df.columns:
        df[c] = df[c].map(lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else _txt(v))
    return df


def run_parallel(tasks, label):
    done = 0
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for fu in as_completed([ex.submit(*t) for t in tasks]):
            fu.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                emit(f"  {label} {done}/{len(tasks)}")


# ---- 0. schema --------------------------------------------------------------
cfg_path = "v2_fetch_config.json"
if os.path.exists(cfg_path) and os.path.exists("v2_schema.csv"):
    cfg = json.load(open(cfg_path))
    emit(f"0. v2_fetch_config.json exists, using it: orbit {cfg['orbit_table']}, mass {cfg['mass_table']}")
else:
    key = q_schema("table_name LIKE 'gaiadr4.%' AND column_name IN "
                   "('significance','nss_solution_type','solution_type','m2_upper',"
                   "'exoplanet_candidate_hrd_proba','mh_gspspec','mh_gspphot')")
    key = key[~key.table_name.str.contains("supp|lite|_qc|test", regex=True)]
    by_t = key.groupby("table_name").column_name.apply(set)

    orbit = ORBIT_TABLE
    if orbit is None:
        cands = [t for t, cs in by_t.items() if "significance" in cs
                 and ({"nss_solution_type", "solution_type"} & cs) and re.search("orbit", t)]
        emit("0. orbit-table candidates: " + ", ".join(cands))
        pref = [t for t in cands if t.endswith("nss_two_body_orbit")]
        orbit = pref[0] if pref else (cands[0] if len(cands) == 1 else None)
    mass = MASS_TABLE
    if mass is None:
        cands = [t for t, cs in by_t.items() if "m2_upper" in cs]
        emit("0. mass-table candidates: " + ", ".join(cands))
        pref = [t for t in cands if "exoplanet_candidate_hrd_proba" in by_t[t]] or cands
        pref = sorted(pref, key=lambda t: ("nss_masses" not in t, len(t)))
        mass = pref[0] if pref else None
    if orbit is None or mass is None:
        raise SystemExit("could not identify the orbit and/or mass table: set ORBIT_TABLE / MASS_TABLE "
                         "in CONFIG to one of the candidates above and rerun")
    mh_tabs = {}
    for c in MH_WANT:
        ts = sorted((t for t, cs in by_t.items() if c in cs),
                    key=lambda t: ("astrophysical_parameters" not in t and "ap_" not in t, t))
        if ts:
            mh_tabs[c] = ts[0]
    schema = q_schema(f"table_name IN ('{orbit}','{mass}','{ACT_TABLE}')")
    schema.to_csv("v2_schema.csv", index=False)
    ocols = set(schema.column_name[schema.table_name == orbit])
    mcols = set(schema.column_name[schema.table_name == mass])
    acols = schema[schema.table_name == ACT_TABLE]
    sol = "nss_solution_type" if "nss_solution_type" in ocols else "solution_type"
    if "significance" not in ocols or "period" not in ocols:
        raise SystemExit(f"{orbit} has no 'significance' or 'period' column; see v2_schema.csv")
    rp = RPRIME_COL
    if rp is None:
        pat = re.compile(r"r'|rprime|r_prime|r_irt|rirt|photospher", re.I)
        hits = acols[(acols.column_name.str.contains(pat) | acols.description.str.contains(pat))
                     & ~acols.column_name.str.contains("uncertainty|error|_err|input|flag", case=False)]
        hits = hits[hits.column_name != "activityindex"]
        emit("0d. photosphere-corrected index candidates in " + ACT_TABLE + ": " +
             ("; ".join(f"{c} ({d[:80]})" for c, d in zip(hits.column_name, hits.description)) or "none"))
        rp = hits.column_name.iloc[0] if len(hits) == 1 else ""
        if len(hits) > 1:
            emit("    several candidates: set RPRIME_COL in CONFIG to the right one to fetch it")
    cfg = dict(orbit_table=orbit, mass_table=mass, act_table=ACT_TABLE, sol_col=sol,
               orbit_has_solution_id="solution_id" in ocols,
               mass_cols=[c for c in MASS_WANT if c in mcols], rprime_col=rp, mh_tables=mh_tabs)
    json.dump(cfg, open(cfg_path, "w"), indent=1)
    emit(f"0. orbit table {orbit} (solution type column '{sol}'), mass table {mass}")
    emit(f"   mass columns: {', '.join(cfg['mass_cols'])}")
    emit(f"   [M/H]: {mh_tabs or 'none found'}; R'_IRT column: {rp or 'none'}")
    for c in ("m1", "m2_lower", "m2_upper", "fluxratio"):
        r = schema[(schema.table_name == mass) & (schema.column_name == c)]
        if len(r):
            emit(f"   0a. {c}: unit '{r.unit.iloc[0]}' - {r.description.iloc[0][:120]}")

ORB, MASS, SOL = cfg["orbit_table"], cfg["mass_table"], cfg["sol_col"]
OSEL = f"o.source_id, o.{SOL} AS soltype, o.period AS orb_period, o.significance AS orb_sig" + \
       (", o.solution_id" if cfg["orbit_has_solution_id"] else "")
MSEL = ", ".join(["source_id"] + cfg["mass_cols"])
RP = cfg["rprime_col"]


def by_ids(ids, make_q, tag, label):
    """Query in chunks of CHUNK source_ids; one csv per chunk under PARTS/tag_*."""
    ids = sorted(set(int(i) for i in ids))
    todo = [i for i in range(0, len(ids), CHUNK) if not os.path.exists(f"{PARTS}/{tag}_{i}.csv")]

    def one(i):
        svc = pyvo.dal.TAPService(GAIA_TAP)
        q = make_q(",".join(map(str, ids[i:i + CHUNK])))
        retry(lambda: tap_async(svc, q, timeout=300), f"{label} chunk {i // CHUNK + 1}").to_csv(
            f"{PARTS}/{tag}_{i}.csv", index=False)
    if todo:
        run_parallel([(one, i) for i in todo], label)
    parts = [pd.read_csv(f"{PARTS}/{tag}_{i}.csv") for i in range(0, len(ids), CHUNK)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ---- A. candidate hosts ------------------------------------------------------
cand_ids = set(pd.read_csv("astro_cands_raw.csv").source_id.dropna().astype("int64"))
if os.path.exists("astro_hosts.csv"):
    cand_ids |= set(pd.read_csv("astro_hosts.csv", usecols=["source_id"]).source_id.astype("int64"))
emit(f"A. {len(cand_ids)} candidate hosts")
co = by_ids(cand_ids, lambda c: f"SELECT {OSEL} FROM {ORB} AS o WHERE o.source_id IN ({c})", "cand_orb", "A. orbits")
co.to_csv("v2_cand_orbits.csv", index=False)
cm = by_ids(cand_ids, lambda c: f"SELECT {MSEL} FROM {MASS} WHERE source_id IN ({c})", "cand_mass", "A. masses")
cm.to_csv("v2_cand_masses.csv", index=False)
emit(f"   v2_cand_orbits.csv: {len(co)} rows for {co.source_id.nunique() if len(co) else 0} stars; "
     f"v2_cand_masses.csv: {len(cm)} rows")

# ---- B. all FGK astrometric-orbit stars with an activity index ---------------
joins, sel_mh = [], []
for k, (c, t) in enumerate(cfg["mh_tables"].items()):
    joins.append(f"LEFT OUTER JOIN {t} AS m{k} ON m{k}.source_id = o.source_id")
    sel_mh.append(f"m{k}.{c} AS {c}")
SELB = (f"SELECT {OSEL}, g.ra, g.dec, g.phot_g_mean_mag AS gmag, g.bp_rp, g.parallax, "
        f"g.parallax_over_error AS plx_snr, g.ruwe, a.activityindex AS act, "
        f"a.activityindex_uncertainty AS act_err, a.activityindex_input AS act_input"
        + (f", a.{RP} AS act_rp" if RP else "") + "".join(", " + s for s in sel_mh)
        + f" FROM {ORB} AS o JOIN gaiadr4.gaia_source AS g ON g.source_id = o.source_id "
        f"JOIN {cfg['act_table']} AS a ON a.source_id = o.source_id " + " ".join(joins)
        + f" WHERE {{where}} AND g.phot_g_mean_mag < {G_LIMIT} AND g.bp_rp BETWEEN {BPRP_MIN} AND {BPRP_MAX}"
        f" AND g.parallax_over_error > {PLX_SNR_MIN} AND a.activityindex IS NOT NULL")
edges = np.linspace(0, NCELLS, N_RANGES + 1).astype(np.int64)
emit(f"B. FGK orbit stars with an activity index, {N_RANGES} sky ranges")


def orbit_range(lo, hi):
    svc = pyvo.dal.TAPService(GAIA_TAP)

    def fetch(a, b):
        return tap_async(svc, SELB.format(where=f"o.source_id >= {a * CELL} AND o.source_id < {b * CELL}"),
                         timeout=300)
    retry(lambda: split_on_timeout(fetch, lo, hi, min_width=50), f"orbit range {lo}").to_csv(
        f"{PARTS}/orb_range_{lo}.csv", index=False)


run_parallel([(orbit_range, int(edges[k]), int(edges[k + 1])) for k in range(N_RANGES)
              if not os.path.exists(f"{PARTS}/orb_range_{int(edges[k])}.csv")], "B. orbit range")
ob = pd.concat([pd.read_csv(f"{PARTS}/orb_range_{int(edges[k])}.csv") for k in range(N_RANGES)],
               ignore_index=True).rename(columns={"gmag": "g"})
ob.to_csv("v2_orbits.csv", index=False)
emit(f"   v2_orbits.csv: {len(ob)} solutions for {ob.source_id.nunique()} stars; types: "
     + ", ".join(f"{k} {v}" for k, v in ob.soltype.astype(str).value_counts().head(8).items()))
om = by_ids(set(ob.source_id), lambda c: f"SELECT {MSEL} FROM {MASS} WHERE source_id IN ({c})",
            "orb_mass", "B. masses")
om.to_csv("v2_orbit_masses.csv", index=False)
emit(f"   v2_orbit_masses.csv: {len(om)} rows")

# ---- C. photosphere-corrected index (only if step 0d found one) ---------------
if RP:
    ids = set(pd.read_csv("activity.csv", usecols=["source_id"]).source_id.astype("int64"))
    if os.path.exists("controls_bright_act.csv"):
        ids |= set(pd.read_csv("controls_bright_act.csv", usecols=["source_id"]).source_id.astype("int64"))
    emit(f"C. {RP} for {len(ids)} stars with an activity index")
    rp = by_ids(ids, lambda c: f"SELECT source_id, {RP} AS act_rp FROM {cfg['act_table']} "
                               f"WHERE source_id IN ({c})", "rprime", "C. R'")
    rp.to_csv("v2_rprime.csv", index=False)
    emit(f"   v2_rprime.csv: {len(rp)} rows")
else:
    emit("C. no photosphere-corrected index column: skipped (secondary outcome not available)")
emit("DONE")
