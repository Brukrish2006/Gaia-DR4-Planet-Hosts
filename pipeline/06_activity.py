"""STEP 6 - chromospheric activity of planet hosts vs matched field stars (exploratory,
added 21 Dec 2026 after the rotation results).  Needs activity.csv from 05.

    nohup python3 -u 06_activity.py > activity.log 2>&1 &

The Gaia activity index is measured for nearly every bright star, so - unlike
rotation - there is no detection selection: every host with an index is compared
with its 10 nearest look-alikes (G, colour, M_G, ecliptic latitude) that also have
one.  Same machinery as the rotation analysis: within-set adjustment, sky-cluster
bootstrap (primary p and interval), placebo with look-alike controls.
"""
import os
import numpy as np
import pandas as pd
import hostvar_stats as hs
from safeio import emit

K, N_PERM, N_PLACEBO, P_EXO_HIGH = 10, 2000, 100, 0.5
KEPLER_BOX = (279.0, 302.0, 36.0, 53.0)


def load(p, **kw):
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


act = pd.read_csv("activity.csv")[["source_id", "act"]]
hosts = pd.read_csv("hosts.csv")
methods = load("host_methods.csv")
if methods is not None:
    hosts = hosts.merge(methods, on="source_id", how="left")
pool = pd.concat([load(f) for f in ("controls.csv", "controls_bright.csv") if os.path.exists(f)])
pool = pool.drop_duplicates("source_id")
astro_raw, cands, props = load("astro_hosts.csv"), load("astro_cands_raw.csv"), load("astro_props.csv")
excl = set(hosts.source_id) | (set(cands.source_id) if cands is not None else set()) | \
       (set(astro_raw.source_id) if astro_raw is not None else set())
pool = pool[~pool.source_id.isin(excl)]

H = hs.prepare(hosts).merge(act, on="source_id", how="inner")
P = hs.prepare(pool).merge(act, on="source_id", how="inner").reset_index(drop=True)
emit(f"with an activity index: {len(H)} hosts, {len(P)} controls")

samples = {}
hj = H.hot_jup.fillna(0) == 1
ra0, ra1, de0, de1 = KEPLER_BOX
kep = (H.ra > ra0) & (H.ra < ra1) & (H.dec > de0) & (H.dec < de1)
samples["all hosts"] = H
samples["PRIMARY: no hot Jupiter"] = H[~hj]
samples["hot Jupiter"] = H[hj]
samples["giant, not hot Jupiter"] = H[(H.giant.fillna(0) == 1) & ~hj]
samples["no giant planet"] = H[H.giant.fillna(0) == 0]
samples["no HJ, Kepler field"] = H[~hj & kep]
samples["no HJ, outside Kepler field"] = H[~hj & ~kep]
if "has_transit" in H:
    tr, rv = H.has_transit.fillna(0) == 1, H.has_rv.fillna(0) == 1
    samples["any transiting planet (no HJ)"] = H[tr & ~hj]
    samples["RV, no transiting planet"] = H[rv & ~tr & ~hj]
for name, (lo, hi) in hs.COLOUR_BINS.items():
    samples["no HJ, colour " + name] = H[~hj & (H.bp_rp >= lo) & (H.bp_rp < hi)]
H2 = None
if astro_raw is not None and cands is not None and "solution_type" in cands:
    A = hs.prepare(astro_raw, ruwe_max=None).merge(act, on="source_id", how="inner")
    st, og = cands.solution_type.fillna("").astype(str), cands.origin.fillna("").astype(str)
    is_ast = st.str.contains("Orbital") | st.str.contains("AstroSpectroSB1")
    exo = set(cands.source_id[is_ast & og.str.contains("ExoProba")])
    other = set(cands.source_id[is_ast]) - exo
    if props is not None and "exoplanet_candidate_hrd_proba" in props:
        hi_p = set(props.source_id[props.exoplanet_candidate_hrd_proba > P_EXO_HIGH])
        H2 = f"DR4 astrometric, P_exo>{P_EXO_HIGH:g}"
        samples[H2] = A[A.source_id.isin(hi_p & set(cands.source_id[is_ast]))]
    samples["DR4 astrometric, exoplanet-selected"] = A[A.source_id.isin(exo)]
    samples["DR4 astrometric, other (BD/low-mass)"] = A[A.source_id.isin(other)]


def test(h, pool, seed=0, n_perm=N_PERM):
    h = h.reset_index(drop=True)
    s = hs.build_sets(h, pool, K, hs.SCALES_BASE, ["act"])
    if s["n_matched"] < 10:
        return dict(n=s["n_matched"], d=np.nan, lo=np.nan, hi=np.nan, p=np.nan, p_perm=np.nan, d_raw=np.nan)
    arr, _ = hs.within_set_adjust(s, h, pool, "act")
    pt = hs.perm_test(arr, "value", n_perm, seed=seed)
    rb = hs.cluster_boot(arr, hs.sky_cluster(h.source_id.to_numpy()[s["host_rows"]]),
                         hs.sky_cluster(pool.source_id.to_numpy()[s["pool_idx"]]), "value", seed=seed + 1)
    return dict(n=s["n_matched"], d=pt["est"], lo=rb["lo"], hi=rb["hi"], p=rb["p"], p_perm=pt["p"],
                d_raw=hs._est(s["act"], "value"),
                ctrl_sd=np.nanstd(s["act"][:, 1:]))


emit(f"\nACTIVITY INDEX: host minus 10 matched controls (units of the index; robust 95% CI)")
rows = []
for name, h in samples.items():
    if len(h) < 20:
        emit(f"{name}: skipped ({len(h)} hosts with an index)")
        continue
    r = test(h, P)
    r.update(sample=name, n_in=len(h))
    rows.append(r)
    emit(f"{name[:38]:38s} d {r['d']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] p={r['p']:.4f} "
         f"(perm {r['p_perm']:.4f}, unadj {r['d_raw']:+.4f}) n={r['n']}/{len(h)}  ctrl sd {r.get('ctrl_sd', np.nan):.4f}")
pd.DataFrame(rows).to_csv("activity_results.csv", index=False)


def placebo(h, pool, trials, seed=0):
    """Look-alike controls posing as hosts (same as the rotation placebo)."""
    rng = np.random.default_rng(seed)
    s = hs.build_sets(h.reset_index(drop=True), pool, K, hs.SCALES_BASE, [])
    out = []
    for t in range(trials):
        pick = np.unique(s["pool_idx"][np.arange(len(s["pool_idx"])), rng.integers(0, K, len(s["pool_idx"]))])
        fake = pool.iloc[pick]
        rest = pool.drop(pool.index[pick]).reset_index(drop=True)
        r = test(fake, rest, seed=seed + 7 * t, n_perm=300)
        out.append((r["d"], r["p"], r["p_perm"]))
    o = pd.DataFrame(out, columns=["d", "p", "p_perm"])
    return (f"robust p<0.05 in {np.mean(o.p < 0.05):.2f} of {trials} trials (permutation {np.mean(o.p_perm < 0.05):.2f});"
            f" mean d {o.d.mean():+.4f} (sd {o.d.std():.4f})")


emit("\nPLACEBO (must be <= ~0.10 robust rejections, mean d ~ 0):")
emit("primary sample: " + placebo(samples["PRIMARY: no hot Jupiter"], P, N_PLACEBO))
if H2 in samples and len(samples[H2]) >= 20:
    emit("astrometric look-alikes: " + placebo(samples[H2], P, N_PLACEBO // 2, seed=1))
emit("wrote activity_results.csv")
