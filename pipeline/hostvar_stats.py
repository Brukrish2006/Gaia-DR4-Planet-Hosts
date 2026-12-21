"""Matched host-vs-control statistics for Gaia DR4 rotational-modulation data (v2).

Every planet host gets k control stars that look the same in Gaia.  We ask
whether the host differs from ITS OWN controls.  Significance comes from a
within-set permutation test: if hosting a planet did nothing, the host would be
interchangeable with its controls.

Three tests (primary first):
  1. PERIOD   log10 P_rot, host minus controls (both detected)   [Binnenfeld-style]
  2. AMP|P    log10 amplitude, host minus controls matched ALSO on log10 P_rot
              (amplitude falls steeply with period, so without this a period
              offset masquerades as an amplitude offset)          [Masuda & Dong lesson]
  3. DETECT   fraction with a DR4 rotation entry (secondary: depends on the
              unmodelled detection function of the Gaia pipeline)

Standard table columns (made by 01_fetch.py):
  source_id, ra, dec, g, bp_rp, parallax, plx_snr, ruwe,
  has_rot (0/1), log_period (NaN if not detected), log_amp (NaN if not detected)
Host files also carry planet covariates (log_minP, log_maxM, giant, method_group).
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EPS = np.radians(23.4393)  # obliquity of the ecliptic
G_STRETCH_BELOW = 11.0   # below this G, matching tolerance in G doubles (0.25 -> 0.5 mag):
                         # Gaia photometry is at its precision floor there, and bright
                         # controls are scarce (amendment 20 Dec 2026, before valid results)
SCALES_BASE = {"g_m": 0.25, "bp_rp": 0.05, "abs_g": 0.30, "sinb": 0.15}
SCALES_PERIOD = {**SCALES_BASE, "log_period": 0.10}   # +/-0.10 dex in period
CUTS = dict(gmax=17.6, ruwe_max=1.4, plx_snr_min=10.0)
COLOUR_BINS = {"bp_rp<0.8 (F/early G)": (-9, 0.8), "0.8-1.2 (G/K)": (0.8, 1.2),
               "1.2-2.0 (K/early M)": (1.2, 2.0), ">2.0 (M)": (2.0, 99)}


def prepare(df, ruwe_max="default"):
    """Same quality cuts for hosts and controls; add matching variables.
    ruwe_max=None waives the RUWE cut (used for astrometric-planet hosts, whose
    own orbital wobble raises RUWE)."""
    df = df.copy()
    rmax = CUTS["ruwe_max"] if ruwe_max == "default" else (np.inf if ruwe_max is None else ruwe_max)
    keep = ((df.g < CUTS["gmax"]) & ((df.ruwe < rmax) | (ruwe_max is None))
            & (df.plx_snr > CUTS["plx_snr_min"]) & (df.parallax > 0) & df.bp_rp.notna())
    df = df[keep].reset_index(drop=True)
    df["abs_g"] = df.g + 5 * np.log10(df.parallax) - 10  # parallax in mas
    df["g_m"] = np.where(df.g < G_STRETCH_BELOW, G_STRETCH_BELOW - 0.5 * (G_STRETCH_BELOW - df.g), df.g)
    ra, dec = np.radians(df.ra), np.radians(df.dec)
    df["sinb"] = np.sin(dec) * np.cos(EPS) - np.cos(dec) * np.sin(EPS) * np.sin(ra)
    df["has_rot"] = df.has_rot.astype(float)
    # a rotation entry without a usable period (missing, zero or negative) is not a detection
    bad = (df.has_rot == 1) & ~np.isfinite(df.log_period.astype(float))
    if bad.any():
        print(f"note: {int(bad.sum())} rotation entries without a valid period set to 'not detected'")
    df.loc[bad, "has_rot"] = 0.0
    for c in ("log_period", "log_amp"):
        df.loc[df.has_rot == 0, c] = np.nan
    return df


_CACHE = []   # (pool object, key, payload); the pool reference keeps ids unique


def _cached(pool, key, make):
    for p, k, v in _CACHE:
        if p is pool and k == key:
            return v
    v = make()
    _CACHE.append((pool, key, v))
    del _CACHE[:-6]
    return v


def _tree(pool, cols, sc, ycol=None):
    """KD-tree over pool rows with finite coordinates (and finite ycol if given)."""
    def make(mask_y):
        P = pool[cols].to_numpy(float) / sc
        ok = np.isfinite(P).all(axis=1)
        if mask_y:
            ok &= np.isfinite(pool[ycol].to_numpy(float))
        good = np.flatnonzero(ok)
        return (cKDTree(P[good]) if len(good) else None), good
    base = _cached(pool, (tuple(cols), tuple(sc), None), lambda: make(False))
    if ycol is None or np.isfinite(pool[ycol].to_numpy(float)[base[1]]).all():
        return base                       # e.g. has_rot: same rows, reuse the tree
    return _cached(pool, (tuple(cols), tuple(sc), ycol), lambda: make(True))


def build_sets(hosts, pool, k, scales, value_cols):
    """k controls inside the tolerance box (Chebyshev) for every host.
    Hosts with fewer than k controls are dropped."""
    assert k >= 2
    cols = list(scales)
    sc = np.array([scales[c] for c in cols])
    tree, good = _tree(pool, cols, sc)
    H = hosts[cols].to_numpy(float) / sc
    hfin = np.isfinite(H).all(axis=1)
    dist = np.full((len(hosts), k), np.inf)
    idx = np.zeros((len(hosts), k), int)
    if tree is not None and len(good) >= k and hfin.any():
        dist[hfin], j = tree.query(H[hfin], k=k, p=np.inf, distance_upper_bound=1.0)
        idx[hfin] = good[np.minimum(j, len(good) - 1)]      # back to original pool rows
    ok = np.isfinite(dist).all(axis=1)
    h, idx = hosts[ok], idx[ok]
    out = dict(n_in=len(hosts), n_matched=int(ok.sum()), host_rows=np.flatnonzero(ok),
               pool_idx=idx, cols=cols, sc=sc)
    for c in value_cols:
        out[c] = np.column_stack([h[c].to_numpy(float), pool[c].to_numpy(float)[idx]])
    return out


def within_set_adjust(s, hosts, pool, ycol):
    """Bias-corrected matching (Abadie & Imbens 2011, linear version).
    The small leftover differences in G, colour, M_G, latitude (and period) between a
    host and its controls can still move y.  Estimate that local gradient beta from
    the CONTROLS ONLY, using within-set variation (set fixed effects), then compare
    y - beta.x instead of y.  Returns (adjusted array shaped like s[ycol], beta)."""
    cols, sc = s["cols"], s["sc"]
    Y = s[ycol]
    n, m = Y.shape
    if n == 0:
        return Y, np.zeros(len(cols))
    Xh = hosts[cols].to_numpy(float)[s["host_rows"]] / sc
    Xc = pool[cols].to_numpy(float)[s["pool_idx"]] / sc            # (n, k, p)
    Yc = Y[:, 1:]
    v = np.isfinite(Yc)
    cnt = v.sum(1)
    use = cnt >= 2
    if use.sum() < 10 * len(cols):
        return Y, np.zeros(len(cols))
    w = v[use][..., None]
    xm = (Xc[use] * w).sum(1) / cnt[use][:, None]
    ym = np.where(v[use], Yc[use], 0).sum(1) / cnt[use]
    Xd = (Xc[use] - xm[:, None, :])[v[use]]
    Yd = (Yc[use] - ym[:, None])[v[use]]
    beta = np.linalg.lstsq(Xd, Yd, rcond=None)[0]
    Xall = np.concatenate([Xh[:, None, :], Xc], axis=1)            # (n, k+1, p)
    return Y - Xall @ beta, beta


def _stat(arr, choice, kind):
    """Per-set host-minus-controls value when column choice[i] plays the host.
    NaN where the set cannot be evaluated."""
    rows = np.arange(arr.shape[0])
    chosen = arr[rows, choice]
    if kind == "detect":
        return chosen - (arr.sum(1) - chosen) / (arr.shape[1] - 1)
    valid = ~np.isnan(arr)
    ch_ok = valid[rows, choice]
    ocnt = valid.sum(1) - ch_ok
    others = np.nansum(arr, 1) - np.where(ch_ok, chosen, 0.0)
    d = chosen - others / np.maximum(ocnt, 1)
    d[~(ch_ok & (ocnt > 0))] = np.nan
    return d


def perm_test(arr, kind, n_perm=5000, n_boot=2000, seed=0):
    nan = dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=0)
    if arr.shape[0] < 10:
        return nan
    rng = np.random.default_rng(seed)
    n, m = arr.shape
    d_obs = _stat(arr, np.zeros(n, int), kind)
    good = d_obs[np.isfinite(d_obs)]
    if len(good) < 10:
        return nan
    obs = good.mean()
    null = np.empty(n_perm)
    for i in range(n_perm):
        d = _stat(arr, rng.integers(0, m, n), kind)
        d = d[np.isfinite(d)]
        null[i] = d.mean() if len(d) else np.nan
    fin = np.isfinite(null)
    p = (1 + np.sum(np.abs(null[fin]) >= abs(obs))) / (1 + fin.sum())
    boots = good[rng.integers(0, len(good), (n_boot, len(good)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(est=obs, lo=lo, hi=hi, p=p, n=len(good))


CLUSTER_LEVEL = 3   # HEALPix level of the sky clusters (768 regions of ~54 deg^2)


def sky_cluster(source_id, level=None):
    """Gaia source_id = HEALPix level-12 nested index * 2^35 + n, so this is the
    level-`level` sky pixel of each star (default: the module's CLUSTER_LEVEL)."""
    level = CLUSTER_LEVEL if level is None else level
    return (np.asarray(source_id, dtype=np.int64) >> 35) >> (2 * (12 - level))


def cluster_boot(arr, host_cl, ctrl_cl, kind, n_boot=1000, seed=0):
    """Two-way sky-cluster bootstrap of the mean host-minus-controls difference.
    Hosts are resampled by THEIR sky region and controls by THEIRS (the control
    pool comes in sky patches), so detection/period patterns that are shared by
    nearby stars (Gaia scanning law, crowding, extinction) widen the interval
    instead of masquerading as signal.  Returns est, lo, hi, p (normal approx)."""
    from scipy.stats import norm
    nan = dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    if arr.shape[0] < 10:
        return nan
    hy, cy = arr[:, 0], arr[:, 1:]
    cv = np.isfinite(cy)
    hv = np.isfinite(hy)
    if (hv & cv.any(axis=1)).sum() < 10:
        return nan
    obs = _est(arr, kind)
    if not np.isfinite(obs):
        return nan
    uh, hinv = np.unique(host_cl, return_inverse=True)
    uc, cinv = np.unique(ctrl_cl, return_inverse=True)
    cinv = cinv.reshape(ctrl_cl.shape)
    cy0 = np.where(cv, cy, 0.0)
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    for b in range(n_boot):
        wh = np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh))[hinv]
        wc = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))[cinv] * cv
        den = wc.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = hy - (cy0 * wc).sum(1) / den
        ok = hv & (den > 0) & (wh > 0)
        est[b] = (wh[ok] * d[ok]).sum() / wh[ok].sum() if ok.any() else np.nan
    se = np.nanstd(est)
    if not np.isfinite(se) or se == 0:
        return nan
    return dict(est=obs, lo=obs - 1.96 * se, hi=obs + 1.96 * se, p=2 * norm.sf(abs(obs) / se))


def _est(arr, kind):
    if arr.shape[0] == 0:
        return np.nan
    d = _stat(arr, np.zeros(arr.shape[0], int), kind)
    d = d[np.isfinite(d)]
    return d.mean() if len(d) else np.nan


def analyze(hosts, pool, k=10, n_perm=5000, seed=0, effects=False, adjust=True):
    """Run the three tests.  adjust=True: bias-corrected matching (tests run on
    residuals y - m(x)); the unadjusted estimates are reported as *_raw.
    If effects=True also return per-host effects."""
    hosts = hosts.reset_index(drop=True)
    s = build_sets(hosts, pool, k, SCALES_BASE, ["has_rot", "log_period"])
    adj = (lambda s_, h_, p_, c_: within_set_adjust(s_, h_, p_, c_)[0]) if adjust else \
          (lambda s_, h_, p_, c_: s_[c_])
    det_arr = adj(s, hosts, pool, "has_rot")
    per_arr = adj(s, hosts, pool, "log_period")
    det = perm_test(det_arr, "detect", n_perm, seed=seed)
    per = perm_test(per_arr, "value", n_perm, seed=seed + 1)
    hcl = sky_cluster(hosts.source_id.to_numpy()[s["host_rows"]])
    ccl = sky_cluster(pool.source_id.to_numpy()[s["pool_idx"]])
    det_r = cluster_boot(det_arr, hcl, ccl, "detect", seed=seed + 5)
    per_r = cluster_boot(per_arr, hcl, ccl, "value", seed=seed + 6)
    hd = hosts[hosts.has_rot == 1].reset_index(drop=True)
    pd_ = pool[pool.has_rot == 1].reset_index(drop=True)
    pd_ = _cached(pool, "detected_subset", lambda: pd_)
    s2 = None
    nanres = perm_test(np.empty((0, 2)), "value")
    amp, amp_cmd, amp_raw = nanres, nanres, np.nan
    amp_r = dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    if len(hd) >= 10 and len(pd_) >= 10 * k:
        s2 = build_sets(hd, pd_, k, SCALES_PERIOD, ["log_amp"])
        amp_arr = adj(s2, hd, pd_, "log_amp")
        amp = perm_test(amp_arr, "value", n_perm, seed=seed + 2)
        amp_r = cluster_boot(amp_arr, sky_cluster(hd.source_id.to_numpy()[s2["host_rows"]]),
                             sky_cluster(pd_.source_id.to_numpy()[s2["pool_idx"]]), "value",
                             seed=seed + 7)
        amp_raw = _est(s2["log_amp"], "value")
        s3 = build_sets(hd, pd_, k, SCALES_BASE, ["log_amp"])  # CMD-only, for comparison
        amp_cmd = perm_test(s3["log_amp"], "value", n_perm=300, seed=seed + 3)
    # ---- POST-HOC (amendment 8): detected hosts vs k DETECTED look-alikes ----
    nanr = dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    pdm, pdm_r, amc, amc_r, n_dm = nanres, nanr, nanres, nanr, 0
    if len(hd) >= 10 and len(pd_) >= 10 * k:
        s4 = build_sets(hd, pd_, k, SCALES_BASE, ["log_period", "log_amp"])
        n_dm = s4["n_matched"]
        h4 = sky_cluster(hd.source_id.to_numpy()[s4["host_rows"]])
        c4 = sky_cluster(pd_.source_id.to_numpy()[s4["pool_idx"]])
        pdm_arr = adj(s4, hd, pd_, "log_period")
        amc_arr = adj(s4, hd, pd_, "log_amp")
        pdm = perm_test(pdm_arr, "value", n_perm, seed=seed + 8)
        amc = perm_test(amc_arr, "value", n_perm, seed=seed + 9)
        pdm_r = cluster_boot(pdm_arr, h4, c4, "value", seed=seed + 10)
        amc_r = cluster_boot(amc_arr, h4, c4, "value", seed=seed + 11)
    res = dict(
        n_hosts=len(hosts), n_matched=s["n_matched"],
        n_detmatch=n_dm,
        d_logP_dm=pdm["est"], p_logP_dm=pdm["p"], d_logP_dm_lo_rob=pdm_r["lo"],
        d_logP_dm_hi_rob=pdm_r["hi"], p_logP_dm_rob=pdm_r["p"],
        d_amp_dm=amc["est"], p_amp_dm=amc["p"], d_amp_dm_lo_rob=amc_r["lo"],
        d_amp_dm_hi_rob=amc_r["hi"], p_amp_dm_rob=amc_r["p"],
        host_det_frac=s["has_rot"][:, 0].mean() if s["n_matched"] else np.nan,
        ctrl_det_frac=s["has_rot"][:, 1:].mean() if s["n_matched"] else np.nan,
        d_det=det["est"], d_det_lo=det["lo"], d_det_hi=det["hi"], p_det=det["p"],
        d_det_raw=_est(s["has_rot"], "detect"),
        n_per=per["n"], d_logP=per["est"], d_logP_lo=per["lo"], d_logP_hi=per["hi"], p_per=per["p"],
        d_logP_raw=_est(s["log_period"], "value"),
        n_amp=amp["n"], d_logamp_fixP=amp["est"], d_logamp_fixP_lo=amp["lo"],
        d_logamp_fixP_hi=amp["hi"], p_amp=amp["p"], d_logamp_fixP_raw=amp_raw,
        d_logamp_cmdonly=amp_cmd["est"], n_amp_matched=s2["n_matched"] if s2 else 0,
        # sky-cluster robust inference (primary from v3.1 on)
        p_det_rob=det_r["p"], d_det_lo_rob=det_r["lo"], d_det_hi_rob=det_r["hi"],
        p_per_rob=per_r["p"], d_logP_lo_rob=per_r["lo"], d_logP_hi_rob=per_r["hi"],
        p_amp_rob=amp_r["p"], d_logamp_fixP_lo_rob=amp_r["lo"], d_logamp_fixP_hi_rob=amp_r["hi"],
    )
    if not effects:
        return res
    z = np.zeros(det_arr.shape[0], int)
    e = pd.DataFrame({"source_id": hosts.source_id.to_numpy()[s["host_rows"]],
                      "d_det": _stat(det_arr, z, "detect"),
                      "d_logP": _stat(per_arr, z, "value")})
    if s2 is not None and s2["n_matched"]:
        e2 = pd.DataFrame({"source_id": hd.source_id.to_numpy()[s2["host_rows"]],
                           "d_logamp": _stat(amp_arr, np.zeros(s2["n_matched"], int), "value")})
        e = e.merge(e2, on="source_id", how="left")
    else:
        e["d_logamp"] = np.nan
    return res, e


def placebo(hosts, pool, k=10, n_trials=100, n_perm=1000, seed=0, adjust=True):
    """Null check: swap real hosts for random look-alike controls and re-run.
    Expect ~0 mean effect and ~5% of trials with p<0.05 in every test."""
    rng = np.random.default_rng(seed)
    s = build_sets(hosts.reset_index(drop=True), pool, k, SCALES_BASE, ["has_rot"])
    pi = s["pool_idx"]
    out = []
    for t in range(n_trials):
        pick = np.unique(pi[np.arange(len(pi)), rng.integers(0, k, len(pi))])
        fake = pool.iloc[pick].reset_index(drop=True)
        rest = pool.drop(pool.index[pick]).reset_index(drop=True)
        r = analyze(fake, rest, k, n_perm, seed=seed + 10 * t, adjust=adjust)
        out.append((r["d_det"], r["p_det"], r["d_logP"], r["p_per"],
                    r["d_logamp_fixP"], r["p_amp"], r["p_det_rob"], r["p_per_rob"], r["p_amp_rob"],
                    r["d_logP_dm"], r["p_logP_dm_rob"], r["d_amp_dm"], r["p_amp_dm_rob"]))
    o = pd.DataFrame(out, columns=["d_det", "p_det", "d_logP", "p_per", "d_amp", "p_amp",
                                   "p_det_rob", "p_per_rob", "p_amp_rob",
                                   "d_logP_dm", "p_logP_dm_rob", "d_amp_dm", "p_amp_dm_rob"])
    return dict(n_trials=n_trials,
                mean_d_det=o.d_det.mean(), frac_p_det_lt_05=(o.p_det < 0.05).mean(),
                mean_d_logP=o.d_logP.mean(), frac_p_per_lt_05=(o.p_per < 0.05).mean(),
                mean_d_amp=o.d_amp.mean(), frac_p_amp_lt_05=(o.p_amp < 0.05).mean(),
                sd_d_det=o.d_det.std(), sd_d_logP=o.d_logP.std(),
                rob_frac_p_det_lt_05=(o.p_det_rob < 0.05).mean(),
                rob_frac_p_per_lt_05=(o.p_per_rob < 0.05).mean(),
                rob_frac_p_amp_lt_05=(o.p_amp_rob < 0.05).mean(),
                mean_d_logP_dm=o.d_logP_dm.mean(), sd_d_logP_dm=o.d_logP_dm.std(),
                rob_frac_p_logP_dm_lt_05=(o.p_logP_dm_rob < 0.05).mean(),
                mean_d_amp_dm=o.d_amp_dm.mean(), sd_d_amp_dm=o.d_amp_dm.std(),
                rob_frac_p_amp_dm_lt_05=(o.p_amp_dm_rob < 0.05).mean())


def dose_response(eff, hosts, covars, y, n_boot=2000, seed=0):
    """Regress the per-host effect y on standardised planet covariates (slope per
    1 SD) with bootstrap CIs over hosts.  Tests whether the host-control offset
    scales with planet detectability or with star-planet interaction strength."""
    d = eff.merge(hosts[["source_id"] + covars].drop_duplicates("source_id"), on="source_id")
    d = d[np.isfinite(d[y]) & np.isfinite(d[covars]).all(axis=1)]
    if len(d) < 30:
        return pd.DataFrame()
    X = d[covars].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    X = np.column_stack([np.ones(len(d)), X])
    yv = d[y].to_numpy(float)
    rng = np.random.default_rng(seed)
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    boots = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        boots[b] = np.linalg.lstsq(X[i], yv[i], rcond=None)[0]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(term=["intercept"] + covars, slope_per_SD=beta, lo=lo, hi=hi,
                             n=len(d), y=y))


# ---- rotation-catalogue quality tiers (Distefano et al. 2026, Sect. 2.3) --------
# Gold: period recovered in >= 2 of the 140-d segments; Silver: in one; Bronze: only
# in the full time series.  No flag is published; tier_authors() applies the
# authors' own reconstruction.
TIER_TOL = 0.20
ALIASES = (30.9, 41.5, 53.7)     # scanning-law spurious peaks (days), mostly Bronze
ALIAS_HALFWIDTH = 1.5


def _as_floats(v):
    """Per-segment periods arrive as arrays, masked arrays or text like '(1.2, 3.4)'."""
    import re
    if v is None:
        return np.empty(0)
    if isinstance(v, (bytes, str)):
        v = v.decode() if isinstance(v, bytes) else v
        return np.array([float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", v)])
    a = np.ma.asarray(v, dtype=float)
    return np.ma.filled(a, np.nan).ravel()


def tier_authors(best_period, pts, num_valid_segments):
    """Gold / Silver / Bronze exactly as in the authors' own script
    (github.com/elisadistefa/A-galactic-census-of-stellar-magnetic-activity,
    scripts/classify_quality_samples.py).  pts = period from the full time series
    (last element of segments_rotation_period).  Rows without a rotation period
    (best_rotation_period = 0: cycle/RV-only entries) get 'NoPeriod'."""
    best = np.asarray(best_period, float)
    pts = np.asarray(pts, float)
    nv = np.asarray(num_valid_segments, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(best - pts) / best
    bronze = (nv == 1) & (best == pts)
    gold = (nv > 2) | ((nv == 2) & (rel > 0.2))
    tier = np.where(gold, "Gold", np.where(bronze, "Bronze", "Silver"))
    return np.where(np.isfinite(best) & (best > 0), tier, "NoPeriod")


def restrict_rotation(df, tiers=None, drop_alias=False, pmax=None):
    """Treat rotation entries outside the allowed tiers / near alias periods /
    above pmax as 'not detected'.  Needs a 'tier' column when tiers is given."""
    d = df.copy()
    ok = d.has_rot.to_numpy() == 1
    if tiers is not None:
        ok &= d["tier"].isin(tiers).to_numpy()
    P = 10 ** d.log_period.to_numpy(float)
    if drop_alias:
        near = np.zeros(len(d), bool)
        for a in ALIASES:
            near |= np.abs(P - a) < ALIAS_HALFWIDTH
        ok &= ~near
    if pmax is not None:
        ok &= P <= pmax
    d["has_rot"] = ok.astype(float)
    d.loc[~ok, ["log_period", "log_amp"]] = np.nan
    return d


# ---- HEALPix nested index from sky position (pure numpy; checked against healpy) ----
def ang2pix_nest(level, ra_deg, dec_deg):
    """HEALPix NESTED pixel index at order `level` (nside = 2**level) of (ra, dec) in degrees."""
    nside = 2 ** level
    ra = np.radians(np.asarray(ra_deg, float)) % (2 * np.pi)
    z = np.sin(np.radians(np.asarray(dec_deg, float)))
    za = np.abs(z)
    tt = ra / (0.5 * np.pi)                                   # in [0, 4)
    face = np.zeros(z.shape, np.int64)
    ix = np.zeros(z.shape, np.int64)
    iy = np.zeros(z.shape, np.int64)
    eq = za <= 2.0 / 3.0
    # equatorial region
    t1 = nside * (0.5 + tt[eq])
    t2 = nside * z[eq] * 0.75
    jp = (t1 - t2).astype(np.int64)
    jm = (t1 + t2).astype(np.int64)
    ifp, ifm = jp // nside, jm // nside
    face[eq] = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    ix[eq] = jm & (nside - 1)
    iy[eq] = nside - (jp & (nside - 1)) - 1
    # polar caps
    po = ~eq
    ntt = np.minimum(tt[po].astype(np.int64), 3)
    tp = tt[po] - ntt
    tmp = nside * np.sqrt(3 * (1 - za[po]))
    jp = np.minimum((tp * tmp).astype(np.int64), nside - 1)
    jm = np.minimum(((1 - tp) * tmp).astype(np.int64), nside - 1)
    north = z[po] >= 0
    face[po] = np.where(north, ntt, ntt + 8)
    ix[po] = np.where(north, nside - jm - 1, jp)
    iy[po] = np.where(north, nside - jp - 1, jm)
    # interleave bits: ix -> even bits, iy -> odd bits
    pix = np.zeros(z.shape, np.int64)
    for b in range(level):
        pix |= ((ix >> b) & 1) << (2 * b)
        pix |= ((iy >> b) & 1) << (2 * b + 1)
    return face * nside * nside + pix
