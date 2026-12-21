"""STEP 10 - robustness checks of the activity result (21 Dec 2026, exploratory).
Needs activity.csv (05), metallicity.csv and controls_bright_act.csv (09).

    nohup python3 -u 10_activity_robust.py > activity_robust.log 2>&1 &

Baseline (as in 06), then:
  1 METALLICITY : add [M/H] to the matching (GSP-Spec, and separately GSP-Phot), and show
                  the [M/H] imbalance of the baseline sets
  2 INPUT APs   : the mix of activityindex_input for hosts vs controls; each input source alone
  3 BINARIES    : astrometric hosts by planet probability and companion-mass upper limit;
                  NASA hosts with RUWE < 1.2 (hosts and controls)
  4 RV HOSTS    : with the all-sky bright controls added to the pool
Placebos for the metallicity-matched primary and astrometric tests.
"""
import os
import warnings
import numpy as np
import pandas as pd
import hostvar_stats as hs
from safeio import emit

warnings.filterwarnings("ignore", message="Mean of empty slice")

K, N_PERM, N_PLACEBO = 10, 2000, 50
MH_SCALE = 0.15                     # [M/H] matching tolerance (dex), my pick
P_EXO_HIGH = 0.5
KEPLER_BOX = (279.0, 302.0, 36.0, 53.0)


def load(p, **kw):
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


act = pd.read_csv("activity.csv")
act = act[["source_id", "act"] + [c for c in ("act_input",) if c in act]]
mh = load("metallicity.csv")
mh_cols = [c for c in (mh.columns if mh is not None else []) if c.startswith("mh_")]
hosts = pd.read_csv("hosts.csv")
methods = load("host_methods.csv")
if methods is not None:
    hosts = hosts.merge(methods, on="source_id", how="left")
pool = pd.concat([load(f) for f in ("controls.csv", "controls_bright.csv") if os.path.exists(f)])
bright_act = load("controls_bright_act.csv")
astro_raw, cands, props = load("astro_hosts.csv"), load("astro_cands_raw.csv"), load("astro_props.csv")
if props is not None and "exoplanet_candidate_hrd_proba" in props:
    # one row per star (a star with several solutions keeps its highest P_exo, as the
    # set-membership selection in 06 did)
    props = props.sort_values("exoplanet_candidate_hrd_proba", ascending=False).drop_duplicates("source_id")
excl = set(hosts.source_id) | (set(cands.source_id) if cands is not None else set()) | \
       (set(astro_raw.source_id) if astro_raw is not None else set())


def attach(df):
    d = df.merge(act, on="source_id", how="inner")
    if mh is not None:
        d = d.merge(mh[["source_id"] + mh_cols], on="source_id", how="left")
    return d


H = attach(hs.prepare(hosts))
P0 = attach(hs.prepare(pool.drop_duplicates("source_id")[lambda d: ~d.source_id.isin(excl)]))
P = P0.reset_index(drop=True)
PB = None
if bright_act is not None:
    ba = bright_act[~bright_act.source_id.isin(excl) & ~bright_act.source_id.isin(P0.source_id)]
    ba = hs.prepare(ba)            # these carry their own act, act_input and [M/H] columns
    keep = [c for c in P0.columns if c in ba.columns]
    PB = pd.concat([P0, ba[keep]], ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)
emit(f"activity stars: hosts {len(H)}, controls {len(P)}" +
     (f", controls incl. all-sky bright set {len(PB)}" if PB is not None else "") +
     f"; [M/H] columns: {', '.join(mh_cols) or 'none'}")

hj = H.hot_jup.fillna(0) == 1
ra0, ra1, de0, de1 = KEPLER_BOX
kep = (H.ra > ra0) & (H.ra < ra1) & (H.dec > de0) & (H.dec < de1)
tr = H.has_transit.fillna(0) == 1 if "has_transit" in H else H.method_group == "Transit"
rv = H.has_rv.fillna(0) == 1 if "has_rv" in H else H.method_group == "RV"
S = {"NASA, no hot Jupiter": H[~hj], "NASA, no HJ, outside Kepler": H[~hj & ~kep],
     "NASA, no HJ, Kepler field": H[~hj & kep], "NASA, hot Jupiter": H[hj],
     "NASA, RV, no transiting planet": H[rv & ~tr & ~hj], "NASA, any RV planet (no HJ)": H[rv & ~hj]}
A = None
if astro_raw is not None and cands is not None and "solution_type" in cands:
    A = attach(hs.prepare(astro_raw, ruwe_max=None))
    st, og = cands.solution_type.fillna("").astype(str), cands.origin.fillna("").astype(str)
    is_ast = set(cands.source_id[st.str.contains("Orbital") | st.str.contains("AstroSpectroSB1")])
    exo = set(cands.source_id[(st.str.contains("Orbital") | st.str.contains("AstroSpectroSB1"))
                              & og.str.contains("ExoProba")])
    A = A[A.source_id.isin(is_ast)]
    if props is not None and "exoplanet_candidate_hrd_proba" in props:
        A = A.merge(props, on="source_id", how="left")
        p = A.exoplanet_candidate_hrd_proba
        S[f"astrometric, P_exo>{P_EXO_HIGH:g}"] = A[p > P_EXO_HIGH]
        S["astrometric, P_exo>0.9"] = A[p > 0.9]
        S["astrometric, 0.5<P_exo<=0.9"] = A[(p > 0.5) & (p <= 0.9)]
        S["astrometric, P_exo<=0.5"] = A[p <= 0.5]
        if "m2_upper" in A:
            q = A.m2_upper.quantile([1 / 3, 2 / 3]).to_numpy()
            S[f"astrometric, m2_upper < {q[0]:.3g}"] = A[A.m2_upper < q[0]]
            S[f"astrometric, m2_upper {q[0]:.3g}-{q[1]:.3g}"] = A[(A.m2_upper >= q[0]) & (A.m2_upper < q[1])]
            S[f"astrometric, m2_upper >= {q[1]:.3g}"] = A[A.m2_upper >= q[1]]
    S["astrometric, exoplanet-selected"] = A[A.source_id.isin(exo)]
    S["astrometric, other (BD/low-mass)"] = A[~A.source_id.isin(exo)]


def test(h, pool, scales=None, seed=0, n_perm=N_PERM, extra=()):
    scales = scales or hs.SCALES_BASE
    h = h.reset_index(drop=True)
    s = hs.build_sets(h, pool, K, scales, ["act"] + list(extra))
    if s["n_matched"] < 10:
        return dict(n=s["n_matched"], d=np.nan, lo=np.nan, hi=np.nan, p=np.nan, s=s)
    arr, _ = hs.within_set_adjust(s, h, pool, "act")
    rb = hs.cluster_boot(arr, hs.sky_cluster(h.source_id.to_numpy()[s["host_rows"]]),
                         hs.sky_cluster(pool.source_id.to_numpy()[s["pool_idx"]]), "value", seed=seed + 1)
    pt = hs.perm_test(arr, "value", n_perm, seed=seed)
    return dict(n=s["n_matched"], d=pt["est"], lo=rb["lo"], hi=rb["hi"], p=rb["p"], s=s)


rows = []


def show(block, name, r, note=""):
    emit(f"{name[:40]:40s} d {r['d']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] p={r['p']:.4f} n={r['n']}{note}")
    rows.append(dict(block=block, sample=name, n=r["n"], d=r["d"], lo=r["lo"], hi=r["hi"], p=r["p"]))


def placebo(h, pool, scales, trials, seed=0):
    scales = scales or hs.SCALES_BASE
    rng = np.random.default_rng(seed)
    s = hs.build_sets(h.reset_index(drop=True), pool, K, scales, [])
    out = []
    for t in range(trials):
        pick = np.unique(s["pool_idx"][np.arange(len(s["pool_idx"])), rng.integers(0, K, len(s["pool_idx"]))])
        r = test(pool.iloc[pick], pool.drop(pool.index[pick]).reset_index(drop=True), scales, seed=7 * t, n_perm=200)
        out.append((r["d"], r["p"]))
    o = pd.DataFrame(out, columns=["d", "p"])
    return f"robust p<0.05 in {np.mean(o.p < 0.05):.2f} of {trials}; mean d {o.d.mean():+.5f} (sd {o.d.std():.5f})"


emit("\n== 0. BASELINE (as in 06) ==")
base = {}
for name, h in S.items():
    if len(h) >= 20:
        base[name] = test(h, P)
        show("baseline", name, base[name])

emit("\n== 1. METALLICITY ==")
for c in mh_cols:
    for name in ["NASA, no hot Jupiter", "NASA, no HJ, outside Kepler", "NASA, hot Jupiter",
                 f"astrometric, P_exo>{P_EXO_HIGH:g}", "astrometric, exoplanet-selected",
                 "astrometric, other (BD/low-mass)"]:
        if name not in base or not np.isfinite(base[name]["d"]):
            continue
        s0 = base[name]["s"]
        hh = S[name].reset_index(drop=True)
        hm = hh[c].to_numpy(float)[s0["host_rows"]]
        cm = P[c].to_numpy(float)[s0["pool_idx"]]
        with np.errstate(all="ignore"):
            imb = np.nanmean(hm - np.nanmean(cm, axis=1))
        h_ok = hh[np.isfinite(hh[c])]
        p_ok = P[np.isfinite(P[c])].reset_index(drop=True)
        # same stars without and with [M/H] in the matching: the change between the two
        # lines is the effect of matching on metallicity, not of losing stars without [M/H]
        show(f"metallicity {c}", f"{name} [stars with {c}]", test(h_ok, p_ok),
             note=f"   ([M/H] imbalance before: {imb:+.3f} dex)")
        r = test(h_ok, p_ok, {**hs.SCALES_BASE, c: MH_SCALE}, extra=(c,))
        after = np.nan
        if np.isfinite(r["d"]):
            with np.errstate(all="ignore"):
                after = np.nanmean(r["s"][c][:, 0] - np.nanmean(r["s"][c][:, 1:], axis=1))
        show(f"metallicity {c}", f"{name} [+{c} matched]", r, note=f"   (after: {after:+.3f} dex)")

emit("\n== 2. INPUT STELLAR PARAMETERS (activityindex_input) ==")
if "act_input" in P:
    mix = pd.DataFrame({"hosts (NASA)": H.act_input.astype(str).value_counts(normalize=True),
                        "controls": P.act_input.astype(str).value_counts(normalize=True)})
    if A is not None:
        mix["astrometric"] = A.act_input.astype(str).value_counts(normalize=True)
    emit(mix.round(3).fillna(0).to_string())
    for src in P.act_input.astype(str).value_counts().index[:3]:
        pp = P[P.act_input.astype(str) == src].reset_index(drop=True)
        for name in ["NASA, no hot Jupiter", f"astrometric, P_exo>{P_EXO_HIGH:g}", "astrometric, other (BD/low-mass)"]:
            if name in S:
                hh = S[name][S[name].act_input.astype(str) == src]
                if len(hh) >= 20:
                    show(f"input {src}", f"{name} [input={src}]", test(hh, pp))

emit("\n== 3. BINARIES ==")
for name in [n for n in S if n.startswith("astrometric")]:
    if name in base:
        show("binaries: astrometric gradient", name, base[name])
r12 = P[P.ruwe < 1.2].reset_index(drop=True)
for name in ["NASA, no hot Jupiter", "NASA, no HJ, outside Kepler"]:
    show("binaries: RUWE<1.2", f"{name} [RUWE<1.2]", test(S[name][S[name].ruwe < 1.2], r12))

emit("\n== 4. RV HOSTS with all-sky bright controls ==")
if PB is not None:
    for name in ["NASA, RV, no transiting planet", "NASA, any RV planet (no HJ)", "NASA, no hot Jupiter",
                 "NASA, no HJ, outside Kepler", f"astrometric, P_exo>{P_EXO_HIGH:g}"]:
        if name in S and len(S[name]) >= 20:
            show("bright pool", f"{name} [+bright pool]", test(S[name], PB))
    if mh_cols:
        c = mh_cols[0]
        pbm = PB[np.isfinite(PB[c])].reset_index(drop=True)
        for name in ["NASA, RV, no transiting planet", "NASA, any RV planet (no HJ)"]:
            hh = S[name][np.isfinite(S[name][c])]
            if len(hh) >= 20:
                show("bright pool + metallicity", f"{name} [+bright, +{c}]", test(hh, pbm, {**hs.SCALES_BASE, c: MH_SCALE}))
else:
    emit("controls_bright_act.csv missing - run 09 first")

emit("\n== PLACEBOS (robust rejections must be <= ~0.10, mean d ~ 0) ==")
if mh_cols:
    c = mh_cols[0]
    pm = P[np.isfinite(P[c])].reset_index(drop=True)
    for name in ["NASA, no hot Jupiter", f"astrometric, P_exo>{P_EXO_HIGH:g}"]:
        if name in S:
            hh = S[name][np.isfinite(S[name][c])]
            if len(hh) >= 20:
                emit(f"{name} [+{c}]: " + placebo(hh, pm, {**hs.SCALES_BASE, c: MH_SCALE}, N_PLACEBO))
if PB is not None and len(S["NASA, any RV planet (no HJ)"]) >= 20:
    emit("NASA, any RV planet [+bright pool]: " + placebo(S["NASA, any RV planet (no HJ)"], PB, None, N_PLACEBO, seed=2))
pd.DataFrame(rows).to_csv("activity_robust_results.csv", index=False)
emit("wrote activity_robust_results.csv")
