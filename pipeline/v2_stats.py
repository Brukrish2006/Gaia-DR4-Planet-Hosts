"""Helpers for the v2 extension (docs/PLAN_v2.md).  Used by 12_activity_v2.py and
test_synthetic.py.  Builds on hostvar_stats (matching, within-set adjustment, sky clusters).

Main pieces
  ms_ridge / overluminosity   main-sequence ridge of the comparison pool, dM_G = M_G - ridge
  flux_ratio_from_dmg         f = 10^(-0.4 dM_G) - 1 (light of an unresolved companion)
  matched_group               host-minus-look-alike arrays for one sample (as v1's test())
  combo                       a linear combination of group means (a difference, or a
                              stratum-weighted difference) with a two-way sky-cluster
                              bootstrap that resamples the SAME sky regions for every group
  lookalike_swap              placebo hosts: one look-alike per host, labels copied
  holm                        Holm-adjusted p-values
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
import hostvar_stats as hs

FGK = (0.55, 1.60)                 # BP-RP range of the FGK cut (about F5 to K5)
MS_CUT = -0.5                      # clean samples: dM_G >= -0.5 mag
SINGLE_BAND = 0.3                  # H7 look-alikes: |dM_G| < 0.3 mag (single main-sequence stars)
SCALES_H7 = {"bp_rp": 0.05, "logd": float(np.log10(1.1)), "sinb": 0.15}   # see amendment 1
MH_SCALE = 0.15
MSUN_PER_MJUP = 9.547919e-4
MSUN_PER_MEARTH = 3.003489e-6


# ---------------------------------------------------------------- main sequence
def ms_ridge(pool, lo=0.2, hi=2.6, width=0.05, min_n=30, giant_cut=2.5, clip=0.75, iters=3):
    """Main-sequence ridge M_G(BP-RP) from pool stars with RUWE < 1.4.
    Per 0.05-mag colour bin: median M_G, then three passes keeping stars within
    +/-0.75 mag of the current median (so giants and white dwarfs in a bin do not pull
    it); stars with M_G < 2.5 are left out first (no main-sequence star at
    BP-RP >= 0.55 is that bright).  Returns (function of BP-RP, table of the bins)."""
    c = pool.bp_rp.to_numpy(float)
    m = pool.abs_g.to_numpy(float)
    ok = np.isfinite(c) & np.isfinite(m) & (pool.ruwe.to_numpy(float) < 1.4) & (m > giant_cut)
    rows = []
    for a in np.arange(lo, hi, width):
        sel = ok & (c >= a) & (c < a + width)
        if sel.sum() < min_n:
            continue
        mm = m[sel]
        med = np.median(mm)
        for _ in range(iters):
            near = mm[np.abs(mm - med) < clip]
            if len(near) < min_n:
                break
            med = np.median(near)
        rows.append((a + width / 2, med, int(sel.sum())))
    tab = pd.DataFrame(rows, columns=["bp_rp", "abs_g_ridge", "n"])
    x, y = tab.bp_rp.to_numpy(), tab.abs_g_ridge.to_numpy()

    def ridge(bp_rp):
        return np.interp(np.asarray(bp_rp, float), x, y, left=np.nan, right=np.nan)
    return ridge, tab


def overluminosity(df, ridge):
    """dM_G = M_G - ridge(BP-RP); negative = brighter than a single main-sequence star."""
    return df.abs_g.to_numpy(float) - ridge(df.bp_rp.to_numpy(float))


def flux_ratio_from_dmg(dmg):
    """An unresolved companion with flux ratio f makes the system brighter by
    2.5 log10(1 + f), so f = 10^(-0.4 dM_G) - 1 (set to 0 below the ridge)."""
    with np.errstate(over="ignore", invalid="ignore"):
        f = 10 ** (-0.4 * np.asarray(dmg, float)) - 1
    return np.where(np.isfinite(f), np.clip(f, 0, None), np.nan)


def add_logd(df):
    df = df.copy()
    df["logd"] = -np.log10(df.parallax.to_numpy(float))       # log10 distance in kpc
    return df


def mass_to_msun(unit):
    """Factor that turns a catalogue mass unit (TAP_SCHEMA unit string) into M_sun;
    None if the unit is not recognised."""
    u = str(unit or "").lower().replace(" ", "").replace("_", "").replace(".", "")
    if any(t in u for t in ("msun", "solmass", "msol", "solarmass")) and "jup" not in u:
        return 1.0
    if "jup" in u:
        return MSUN_PER_MJUP
    if "earth" in u or "mearth" in u or "geomass" in u:
        return MSUN_PER_MEARTH
    return None


# ---------------------------------------------------------------- matched groups
def matched_group(sample, pool, scales, ycol="act", k=10, extra=()):
    """Host-minus-look-alike arrays for one sample, exactly as v1's activity test:
    k nearest look-alikes in the tolerance box, within-set linear adjustment fitted on
    the look-alikes only, sky clusters for the bootstrap.  None if < 10 hosts match."""
    h = sample.reset_index(drop=True)
    s = hs.build_sets(h, pool, k, scales, [ycol] + list(extra))
    if s["n_matched"] < 10:
        return None
    arr, _ = hs.within_set_adjust(s, h, pool, ycol)
    return dict(arr=arr,
                hcl=hs.sky_cluster(h.source_id.to_numpy()[s["host_rows"]]),
                ccl=hs.sky_cluster(pool.source_id.to_numpy()[s["pool_idx"]]),
                rows=h.iloc[s["host_rows"]].reset_index(drop=True),
                ctrl_ids=pool.source_id.to_numpy()[s["pool_idx"]],
                n=int(s["n_matched"]), sets=s)


def subgroup(g, mask):
    """The part of a matched group whose hosts satisfy mask (over g['rows'])."""
    mask = np.asarray(mask, bool)
    if g is None or mask.sum() == 0:
        return None
    return dict(arr=g["arr"][mask], hcl=g["hcl"][mask], ccl=g["ccl"][mask],
                rows=g["rows"][mask].reset_index(drop=True), ctrl_ids=g["ctrl_ids"][mask],
                n=int(mask.sum()))


def group_mean(g):
    return hs._est(g["arr"], "value") if g is not None and g["n"] else np.nan


def _weighted_mean(arr, wh, wc):
    hy, cy = arr[:, 0], arr[:, 1:]
    cv = np.isfinite(cy)
    w = wc * cv
    den = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = hy - (np.where(cv, cy, 0.0) * w).sum(1) / den
    ok = np.isfinite(hy) & (den > 0) & (wh > 0)
    return (wh[ok] * d[ok]).sum() / wh[ok].sum() if ok.any() else np.nan


def combo(groups, coefs, n_boot=1000, seed=0):
    """Estimate sum_g coef_g * mean_g with a two-way sky-cluster bootstrap.
    Host sky regions and look-alike sky regions are resampled separately (as in v1),
    and the same draw is applied to every group, so groups that share sky regions or
    look-alikes are handled correctly.  Returns est, se, lo, hi, p (normal approx),
    the group means and their sizes."""
    nan = dict(est=np.nan, se=np.nan, lo=np.nan, hi=np.nan, p=np.nan,
               parts=[np.nan] * len(groups), ns=[0] * len(groups))
    if any(g is None or g["n"] < 10 for g in groups):
        return {**nan, "ns": [0 if g is None else g["n"] for g in groups]}
    parts = [group_mean(g) for g in groups]
    obs = float(sum(c * e for c, e in zip(coefs, parts)))
    if not np.isfinite(obs):
        return nan
    uh = np.unique(np.concatenate([g["hcl"] for g in groups]))
    uc = np.unique(np.concatenate([g["ccl"].ravel() for g in groups]))
    hi_ = [np.searchsorted(uh, g["hcl"]) for g in groups]
    ci_ = [np.searchsorted(uc, g["ccl"]) for g in groups]
    rng = np.random.default_rng(seed)
    est = np.empty(n_boot)
    for b in range(n_boot):
        wh = np.bincount(rng.integers(0, len(uh), len(uh)), minlength=len(uh))
        wc = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))
        tot = 0.0
        for g, c, a, bb in zip(groups, coefs, hi_, ci_):
            v = _weighted_mean(g["arr"], wh[a], wc[bb])
            if not np.isfinite(v):
                tot = np.nan
                break
            tot += c * v
        est[b] = tot
    se = float(np.nanstd(est))
    if not np.isfinite(se) or se == 0:
        return {**nan, "est": obs, "parts": parts, "ns": [g["n"] for g in groups]}
    return dict(est=obs, se=se, lo=obs - 1.96 * se, hi=obs + 1.96 * se,
                p=float(2 * norm.sf(abs(obs) / se)), parts=parts, ns=[g["n"] for g in groups])


def tertile_edges(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return np.quantile(x, [1 / 3, 2 / 3]) if len(x) >= 3 else np.array([np.nan, np.nan])


def tertile_of(x, edges):
    x = np.asarray(x, float)
    t = np.where(x < edges[0], 0, np.where(x < edges[1], 1, 2))
    return np.where(np.isfinite(x), t, -1)


def strata_contrast(gs, gd, key, edges, min_count=30):
    """H8 design: split two matched groups (S-sub, S-dark) into tertiles of `key`
    (orbit significance; edges set on S-sub), merge strata with fewer than min_count
    S-dark hosts (lowest into middle first, then the top one; one stratum if still
    short) and weight both groups by S-sub's share of hosts in each stratum.
    Use with combo(subs + darks, w + (-w))."""
    ts = tertile_of(gs["rows"][key], edges)
    td = tertile_of(gd["rows"][key], edges)
    strata = [[0], [1], [2]]

    def count(s):
        return int(np.isin(td, s).sum())
    if count(strata[0]) < min_count:
        strata = [[0, 1], [2]]
    if count(strata[-1]) < min_count:
        strata = strata[:-2] + [strata[-2] + strata[-1]]
    if len(strata) > 1 and min(count(s) for s in strata) < min_count:
        strata = [[0, 1, 2]]
    subs = [subgroup(gs, np.isin(ts, s)) for s in strata]
    darks = [subgroup(gd, np.isin(td, s)) for s in strata]
    w = np.array([0 if g is None else g["n"] for g in subs], float)
    w = w / w.sum() if w.sum() else w
    return dict(gs=gs, gd=gd, subs=subs, darks=darks, w=w, strata=strata, ts=ts, td=td)


def lookalike_swap(sample, pool, scales, k, rng, label_cols=()):
    """Placebo: for each host draw one of its k look-alikes to pose as the host, copy
    the host's labels to it, and remove the chosen stars from the pool.
    Returns (fake hosts, remaining pool)."""
    h = sample.reset_index(drop=True)
    s = hs.build_sets(h, pool, k, scales, [])
    n = s["n_matched"]
    pick = s["pool_idx"][np.arange(n), rng.integers(0, k, n)]
    uniq, first = np.unique(pick, return_index=True)
    fake = pool.iloc[uniq].reset_index(drop=True).copy()
    src = h.iloc[s["host_rows"][first]].reset_index(drop=True)
    for c in label_cols:
        fake[c] = src[c].to_numpy()
    rest = pool.drop(pool.index[uniq]).reset_index(drop=True)
    return fake, rest


def holm(pvals):
    """Holm step-down adjusted p-values (NaN stays NaN)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    fin = np.flatnonzero(np.isfinite(p))
    order = fin[np.argsort(p[fin])]
    m = len(order)
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out
