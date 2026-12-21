"""STEP 2 - matched host-vs-control comparison (v3.1; plan frozen 20 Dec 2026, amended
the same day before any valid result - see README "Amendments").

    nohup python3 02_analyze.py > analyze.log 2>&1 &
    options: --k 10  --perm 2000  --placebo 100  --quick (fast smoke test)

Needs hosts.csv and controls.csv (01_fetch.py).  Uses, if present:
controls_bright.csv, host_methods.csv, astro_hosts.csv, rot_tiers.csv (03_fetch_extras.py),
astro_cands_raw.csv (with text columns: diag.py or 03), astro_props.csv (04_fetch_astro_props.py).
Writes results_v3.csv, effects.csv, dose_response.csv, results_v3.png.

Inference: the PRIMARY p-value and 95% interval come from a sky-cluster bootstrap
("rob"), because Gaia's rotation detection is correlated across nearby sky and a
plain permutation test then gives p-values that are far too small (shown on
synthetic data in test_synthetic.py, scenario E).  Permutation p is shown in brackets.
READ THE PLACEBO LINES FIRST: robust rejection rates must be <= ~10%.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hostvar_stats as hs
from safeio import emit

# ----------------------------- CONFIG --------------------------------------
P_EXO_HIGH = 0.5        # "high-confidence" planet candidate (DR4 catalogue definition)
MIN_HOSTS = 20          # skip strata with fewer hosts; below 50 the result is flagged "small"
KEPLER_BOX = (279.0, 302.0, 36.0, 53.0)   # ra_min, ra_max, dec_min, dec_max (deg)
# ---------------------------------------------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--perm", type=int, default=2000)
ap.add_argument("--placebo", type=int, default=100)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
if a.quick:
    a.perm, a.placebo = 300, 10


def load(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


hosts_raw = pd.read_csv("hosts.csv")
pool_raw = pd.read_csv("controls.csv")
bright = load("controls_bright.csv")
methods = load("host_methods.csv")
astro_raw = load("astro_hosts.csv")
cands = load("astro_cands_raw.csv")
props = load("astro_props.csv")
tiers = load("rot_tiers.csv")
if tiers is not None:   # a single segment period may be the full-series one -> Bronze (conservative)
    if "n_seg" in tiers:
        tiers.loc[(tiers.tier == "Silver") & (tiers.n_seg == 1), "tier"] = "Bronze"
    tiers = tiers[["source_id", "tier"]]

if bright is not None:
    pool_raw = pd.concat([pool_raw, bright], ignore_index=True).drop_duplicates("source_id")
if methods is not None:
    hosts_raw = hosts_raw.merge(methods, on="source_id", how="left")
excl = set(hosts_raw.source_id)
if astro_raw is not None:
    excl |= set(astro_raw.source_id)
if cands is not None:
    excl |= set(cands.source_id)
pool_raw = pool_raw[~pool_raw.source_id.isin(excl)]
frames = [hosts_raw, pool_raw] + ([astro_raw] if astro_raw is not None else [])
# a DR4 rotation row with period 0 = cycle/RV-only entry, NOT a rotation detection
for f in frames:
    f["row0"] = ((f.has_rot == 1) & f.log_period.isna()).astype(float)
if tiers is not None:
    frames = [f.merge(tiers, on="source_id", how="left") for f in frames]
    for f in frames:
        f["tier"] = f.tier.fillna("Bronze")
hosts_raw, pool_raw = frames[0], frames[1]
astro_raw = frames[2] if astro_raw is not None else None

hosts = hs.prepare(hosts_raw)
pool = hs.prepare(pool_raw).reset_index(drop=True)

# ---- astrometric-candidate host samples -------------------------------------
astro, H2 = {}, None
if astro_raw is not None and cands is not None and "solution_type" in cands:
    st = cands.solution_type.fillna("").astype(str)
    og = cands.origin.fillna("").astype(str)
    is_ast = st.str.contains("Orbital") | st.str.contains("AstroSpectroSB1")
    exo = set(cands.source_id[is_ast & og.str.contains("ExoProba")])
    other = set(cands.source_id[is_ast]) - exo
    A = hs.prepare(astro_raw, ruwe_max=None)      # the planet's wobble raises RUWE
    R = hs.prepare(astro_raw)
    if props is not None:
        pcol = next((c for c in props if "exoplanet_candidate_hrd_proba" in c), None)
        if pcol:
            hi = set(props.source_id[pd.to_numeric(props[pcol], errors="coerce") > P_EXO_HIGH])
            H2 = f"DR4 astrometric, P_exo>{P_EXO_HIGH:g}"
            astro[H2] = A[A.source_id.isin(hi & set(cands.source_id[is_ast]))]
    astro["DR4 astrometric, exoplanet-selected"] = A[A.source_id.isin(exo)]
    astro["DR4 astrometric, exo-selected, RUWE<1.4"] = R[R.source_id.isin(exo)]
    astro["DR4 astrometric, other (BD/low-mass)"] = A[A.source_id.isin(other)]
    H2 = H2 or "DR4 astrometric, exoplanet-selected"
elif astro_raw is not None:
    emit("note: astro_cands_raw.csv lacks text columns (run diag.py) - astrometric samples skipped")

emit(f"{len(hosts)} hosts, {len(pool)} controls" + (" (incl. bright supplement)" if bright is not None else "")
     + "; astrometric samples: " + (", ".join(f"{k} {len(v)}" for k, v in astro.items()) or "none"))

if tiers is not None:
    VARIANTS = {"baseline: all tiers": dict(tiers=None),
                "PRIMARY: Gold+Silver, no aliases": dict(tiers=["Gold", "Silver"], drop_alias=True),
                "Gold only, no aliases": dict(tiers=["Gold"], drop_alias=True),
                "Gold+Silver, P<=20 d": dict(tiers=["Gold", "Silver"], drop_alias=True, pmax=20)}
else:
    emit("note: no rot_tiers.csv yet - PRIMARY uses all tiers with alias periods removed")
    VARIANTS = {"baseline: all tiers": dict(tiers=None),
                "PRIMARY: all tiers, no aliases": dict(tiers=None, drop_alias=True),
                "all tiers, P<=20 d": dict(tiers=None, drop_alias=True, pmax=20)}
PRIMARY = [v for v in VARIANTS if v.startswith("PRIMARY")][0]


def strata(h):
    one = np.ones(len(h), bool)
    hj = h.hot_jup.fillna(0).to_numpy() == 1
    gi = h.giant.fillna(0).to_numpy() == 1
    ra0, ra1, de0, de1 = KEPLER_BOX
    kep = ((h.ra > ra0) & (h.ra < ra1) & (h.dec > de0) & (h.dec < de1)).to_numpy()
    s = {"all hosts": one, "PRIMARY: no hot Jupiter": ~hj, "hot Jupiter": hj,
         "giant, not hot Jupiter": gi & ~hj, "no giant planet": ~gi,
         "no HJ, Kepler field": ~hj & kep, "no HJ, outside Kepler field": ~hj & ~kep}
    if "has_transit" in h:
        tr, rv = h.has_transit.fillna(0).to_numpy() == 1, h.has_rv.fillna(0).to_numpy() == 1
        s.update({"any transiting planet": tr & ~hj, "RV, no transiting planet": rv & ~tr & ~hj,
                  "imaging": h.has_imaging.fillna(0).to_numpy() == 1,
                  "astrometry (NASA)": h.has_astrometry.fillna(0).to_numpy() == 1})
    else:
        s.update({"transit-discovered": (h.method_group == "Transit").to_numpy() & ~hj,
                  "RV, no transiting planet": (h.method_group == "RV").to_numpy() & ~hj})
    for name, (lo, hi) in hs.COLOUR_BINS.items():
        s["no HJ, colour " + name] = ((h.bp_rp >= lo) & (h.bp_rp < hi)).to_numpy() & ~hj
    return s


def show(name, r):
    small = "  (small)" if r["n_hosts"] < 50 else ""
    emit(f"{name}: matched {r['n_matched']}/{r['n_hosts']}{small}")
    if r["n_hosts"] and r["n_matched"] < 0.8 * r["n_hosts"]:
        emit("   WARNING: many hosts lack enough look-alike controls")
    emit(f"   PERIOD d_logP {r['d_logP']:+.3f} [{r['d_logP_lo_rob']:+.3f},{r['d_logP_hi_rob']:+.3f}]"
         f" p={r['p_per_rob']:.4f} (perm {r['p_per']:.4f}, unadj {r['d_logP_raw']:+.3f}) n={r['n_per']}")
    emit(f"   AMP|P  d_amp  {r['d_logamp_fixP']:+.3f} [{r['d_logamp_fixP_lo_rob']:+.3f},"
         f"{r['d_logamp_fixP_hi_rob']:+.3f}] p={r['p_amp_rob']:.4f} (perm {r['p_amp']:.4f})"
         f" n={r['n_amp']}")
    emit(f"   DET-MATCHED (post hoc) d_logP {r['d_logP_dm']:+.3f} [{r['d_logP_dm_lo_rob']:+.3f},"
         f"{r['d_logP_dm_hi_rob']:+.3f}] p={r['p_logP_dm_rob']:.4f} | d_amp {r['d_amp_dm']:+.3f} "
         f"[{r['d_amp_dm_lo_rob']:+.3f},{r['d_amp_dm_hi_rob']:+.3f}] p={r['p_amp_dm_rob']:.4f} n={r['n_detmatch']}")
    emit(f"   DETECT host {r['host_det_frac']:.3f} vs ctrl {r['ctrl_det_frac']:.3f}"
         f" d={r['d_det']:+.3f} [{r['d_det_lo_rob']:+.3f},{r['d_det_hi_rob']:+.3f}]"
         f" p={r['p_det_rob']:.4f} (perm {r['p_det']:.4f})")


# ---- diagnostic: are hosts over-represented among period-0 rows? -----------
s0 = hs.build_sets(hosts, pool, a.k, hs.SCALES_BASE, ["row0"])
if s0["n_matched"]:
    emit(f"diagnostic: DR4 period-0 (cycle/RV-only) rows: hosts {s0['row0'][:, 0].mean():.3f} vs "
         f"matched controls {s0['row0'][:, 1:].mean():.3f} (n={s0['n_matched']})")

rows = []
for vname, vopt in VARIANTS.items():
    emit(f"\n===== {vname} =====")
    pv = hs.restrict_rotation(pool, **vopt)
    hv = hs.restrict_rotation(hosts, **vopt)
    samples = [(n, hv[m]) for n, m in strata(hv).items()]
    samples += [(n, hs.restrict_rotation(h, **vopt)) for n, h in astro.items()]
    for sname, sub in samples:
        if len(sub) < MIN_HOSTS:
            emit(f"{sname}: skipped ({len(sub)} hosts)")
            continue
        r = hs.analyze(sub.reset_index(drop=True), pv, k=a.k, n_perm=a.perm)
        r.update(variant=vname, stratum=sname)
        rows.append(r)
        show(sname, r)
res = pd.DataFrame(rows)
res.to_csv("results_v3.csv", index=False)

# ---- dose-response on the primary variant and primary sample ----
pv = hs.restrict_rotation(pool, **VARIANTS[PRIMARY])
hv = hs.restrict_rotation(hosts, **VARIANTS[PRIMARY])
prim = hv[strata(hv)["PRIMARY: no hot Jupiter"]].reset_index(drop=True)
_, eff = hs.analyze(prim, pv, k=a.k, n_perm=200, effects=True)
eff.to_csv("effects.csv", index=False)
covs = [c for c in ["log_minP", "log_maxM"] if c in prim.columns]
dr = [hs.dose_response(eff, prim, covs, y) for y in ["d_logP", "d_logamp", "d_det"]]
dr = [d for d in dr if len(d)]
if dr:
    dr = pd.concat(dr)
    dr.to_csv("dose_response.csv", index=False)
    emit("\nDOSE-RESPONSE, primary sample (slope per 1 SD; CI excluding 0 = scaling):")
    emit(dr.round(3).to_string(index=False))


def fmt(pl):
    return (f"robust p<0.05: det {pl['rob_frac_p_det_lt_05']:.2f}, period {pl['rob_frac_p_per_lt_05']:.2f},"
            f" amp {pl['rob_frac_p_amp_lt_05']:.2f}\n  permutation p<0.05: det {pl['frac_p_det_lt_05']:.2f},"
            f" period {pl['frac_p_per_lt_05']:.2f}, amp {pl['frac_p_amp_lt_05']:.2f}"
            f"\n  mean d_logP {pl['mean_d_logP']:+.4f} (sd {pl['sd_d_logP']:.4f}),"
            f" mean d_det {pl['mean_d_det']:+.4f}"
            f"\n  post-hoc det-matched: robust p<0.05 period {pl['rob_frac_p_logP_dm_lt_05']:.2f},"
            f" amp {pl['rob_frac_p_amp_dm_lt_05']:.2f}; mean d_logP {pl['mean_d_logP_dm']:+.4f}"
            f" (sd {pl['sd_d_logP_dm']:.4f}), mean d_amp {pl['mean_d_amp_dm']:+.4f} (sd {pl['sd_d_amp_dm']:.4f})")


emit("\nPLACEBO (look-alike controls posing as hosts; robust rates must be <= ~0.10):")
pl = hs.placebo(prim, pv, k=a.k, n_trials=a.placebo, n_perm=300)
emit("primary sample:")
emit(fmt(pl))
if H2 in astro:
    ah = hs.restrict_rotation(astro[H2], **VARIANTS[PRIMARY])
    if len(ah) >= MIN_HOSTS:
        pla = hs.placebo(ah, pv, k=a.k, n_trials=max(10, a.placebo // 2), n_perm=300)
        emit("astrometric look-alikes:")
        emit(fmt(pla))


def get(stratum, variant=PRIMARY):
    m = (res.stratum == stratum) & (res.variant == variant)
    return res[m].iloc[0] if m.any() else None


emit("\nPRE-REGISTERED TESTS (" + PRIMARY + "; robust 95% CI and p):")
for label, st, expect in [
        ("H1 non-HJ hosts slower", "PRIMARY: no hot Jupiter", "> 0 (Kepler: ~+0.06 dex)"),
        ("H2 astrometric hosts", H2 or "-", "> 0 => physics; ~0 => selection"),
        ("H3 hot Jupiters spun up", "hot Jupiter", "< 0"),
        ("H4a any transit", "any transiting planet", "compare with H4b"),
        ("H4b RV, no transit", "RV, no transiting planet", "compare with H4a")]:
    r = get(st)
    if r is None:
        emit(f"{label}: not available")
        continue
    emit(f"{label}: d_logP {r['d_logP']:+.3f} [{r['d_logP_lo_rob']:+.3f},{r['d_logP_hi_rob']:+.3f}] "
         f"p={r['p_per_rob']:.4f} n={r['n_per']}  expect {expect}")

emit("\nPOST-HOC, detection-matched design (amendment 8; each detected host vs 10 detected look-alikes):")
for vname in VARIANTS:
    for st in ["PRIMARY: no hot Jupiter", "hot Jupiter", "no HJ, Kepler field", "no HJ, outside Kepler field",
               "any transiting planet", H2 or "-", "DR4 astrometric, exoplanet-selected",
               "DR4 astrometric, other (BD/low-mass)"]:
        r = get(st, vname)
        if r is None or not np.isfinite(r["d_logP_dm"]):
            continue
        emit(f"{vname[:22]:22s} | {st[:34]:34s} d_logP {r['d_logP_dm']:+.3f} [{r['d_logP_dm_lo_rob']:+.3f},"
             f"{r['d_logP_dm_hi_rob']:+.3f}] | d_amp {r['d_amp_dm']:+.3f} [{r['d_amp_dm_lo_rob']:+.3f},"
             f"{r['d_amp_dm_hi_rob']:+.3f}] n={r['n_detmatch']}")

pr = res[res.variant == PRIMARY].reset_index(drop=True)
fig, ax = plt.subplots(1, 4, figsize=(18, 0.35 * len(pr) + 2), sharey=True)
y = np.arange(len(pr))[::-1]
for axi, col, lo_c, hi_c, lab in [
        (ax[0], "d_logP", "d_logP_lo_rob", "d_logP_hi_rob", "log10 P_rot (pre-registered)"),
        (ax[1], "d_logP_dm", "d_logP_dm_lo_rob", "d_logP_dm_hi_rob", "log10 P_rot (det-matched, post hoc)"),
        (ax[2], "d_amp_dm", "d_amp_dm_lo_rob", "d_amp_dm_hi_rob", "log10 amplitude (det-matched)"),
        (ax[3], "d_det", "d_det_lo_rob", "d_det_hi_rob", "detection fraction")]:
    lo, hi = pr[lo_c], pr[hi_c]
    axi.errorbar(pr[col], y, xerr=[(pr[col] - lo).clip(lower=0), (hi - pr[col]).clip(lower=0)],
                 fmt="o", capsize=3)
    axi.axvline(0, color="grey", lw=0.8)
    axi.set_xlabel(lab)
ax[0].set_yticks(y)
ax[0].set_yticklabels(pr.stratum)
ax[1].set_title(PRIMARY + " (95% sky-cluster bootstrap intervals)")
fig.tight_layout()
fig.savefig("results_v3.png", dpi=150)
emit("wrote results_v3.csv, effects.csv, dose_response.csv, results_v3.png")
