"""Sanity tests of hostvar_stats on fake data with KNOWN injected effects.
Run:  python3 test_synthetic.py        (no internet needed, ~1-2 min)

A  period +0.06 dex and amplitude-at-fixed-period -0.10 dex are recovered
B  no effect -> nothing flagged, placebo rejects ~5%
C  hosts rotate slower but have NO true amplitude effect: matching on period
   gives ~0, matching on colour/magnitude alone gives a false negative offset
D  dose-response: effect grows with a planet covariate; slope recovered, a
   covariate with no effect gives slope ~0
E  null, but detection and period share sky-patch effects (like Gaia's scanning
   law) and hosts are clumped (like the Kepler field): permutation p-values
   over-reject, the sky-cluster bootstrap p-values should not
"""
import numpy as np
import pandas as pd
import hostvar_stats as hs


def fake_stars(n, rng, host_like=False):
    g = rng.uniform(6, 14, n) if host_like else rng.uniform(6, 17.5, n)
    bp_rp = rng.normal(1.0 if host_like else 1.2, 0.35, n).clip(0.3, 3.0)
    abs_g = 4.5 + 3.0 * (bp_rp - 0.8) + rng.normal(0, 0.6, n)
    parallax = 10 ** (-(g - abs_g - 10) / 5.0)  # mas
    return pd.DataFrame(dict(
        source_id=np.arange(n), ra=rng.uniform(0, 360, n),
        dec=np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
        g=g, bp_rp=bp_rp, parallax=parallax, plx_snr=50.0, ruwe=1.0))


def add_rotation(df, rng, d_logP=0.0, d_amp=0.0, det_scale=1.0):
    """Latent period/amplitude for every star; detection depends on g, colour, period."""
    n = len(df)
    lp = 0.8 + 0.5 * (df.bp_rp - 1.0) + rng.normal(0, 0.25, n) + d_logP
    la = -1.0 - 0.9 * (lp - 1.0) - 0.08 * (df.g - 10) + rng.normal(0, 0.25, n) + d_amp
    logit = 1.5 - 0.35 * (df.g - 10) + 1.2 * (df.bp_rp - 1.0) - 1.0 * (lp - 1.0)
    det = rng.random(n) < 1 / (1 + np.exp(-logit)) * det_scale
    df["has_rot"] = det.astype(int)
    df["log_period"] = np.where(det, lp, np.nan)
    df["log_amp"] = np.where(det, la, np.nan)
    return df


def scenario(name, d_logP, d_amp, seed, n_pool=150000, n_host=3000, k=10):
    rng = np.random.default_rng(seed)
    pool = hs.prepare(add_rotation(fake_stars(n_pool, rng), rng))
    hosts = hs.prepare(add_rotation(fake_stars(n_host, rng, True), rng, d_logP, d_amp))
    r = hs.analyze(hosts, pool, k=k, n_perm=2000, seed=seed)
    pl = hs.placebo(hosts, pool, k=k, n_trials=40, n_perm=300, seed=seed)
    print(f"\n=== {name}: injected d_logP {d_logP:+}, d_amp|P {d_amp:+} ===")
    print(f"matched {r['n_matched']}/{r['n_hosts']}")
    print(f"PERIOD   d_logP  {r['d_logP']:+.3f} [{r['d_logP_lo']:+.3f},{r['d_logP_hi']:+.3f}] p={r['p_per']:.4f} (n={r['n_per']})")
    print(f"AMP|P    d_amp   {r['d_logamp_fixP']:+.3f} [{r['d_logamp_fixP_lo']:+.3f},{r['d_logamp_fixP_hi']:+.3f}] "
          f"p={r['p_amp']:.4f} (n={r['n_amp']})   | CMD-only matching: {r['d_logamp_cmdonly']:+.3f}")
    print(f"DETECT   d_det   {r['d_det']:+.3f} p={r['p_det']:.4f}")
    print(f"placebo: frac p<0.05  det={pl['frac_p_det_lt_05']:.2f} period={pl['frac_p_per_lt_05']:.2f} "
          f"amp={pl['frac_p_amp_lt_05']:.2f}")
    return r, pl


def dose_scenario(seed=7, n_pool=150000, n_host=5000, k=10):
    rng = np.random.default_rng(seed)
    pool = add_rotation(fake_stars(n_pool, rng), rng)
    hosts = fake_stars(n_host, rng, True)
    z_true = rng.normal(0, 1, n_host)       # covariate that drives the effect
    z_null = rng.normal(0, 1, n_host)       # covariate that does not
    hosts["log_minP"], hosts["log_maxM"] = z_true, z_null
    # effect on amplitude-at-fixed-period = -0.10 per SD of z_true
    hosts = add_rotation(hosts, rng, 0.0, 0.0)
    hosts["log_amp"] = hosts.log_amp - 0.10 * z_true
    pool, hosts = hs.prepare(pool), hs.prepare(hosts)
    r, eff = hs.analyze(hosts, pool, k=k, n_perm=500, seed=seed, effects=True)
    dr = hs.dose_response(eff, hosts, ["log_minP", "log_maxM"], "d_logamp")
    print("\n=== D: dose-response (true slope on log_minP = -0.10/SD, on log_maxM = 0) ===")
    print(dr.round(3).to_string(index=False))
    return dr


def sky_scenario(seed=11, n_patch=200, per_patch=1000, n_host=3000, k=10, trials=30):
    """NULL data where detection and period share a sky-patch random effect
    (like Gaia's scanning law), controls come in patches and hosts in clumps
    (like the Kepler field).  Plain permutation p-values should over-reject;
    the sky-cluster bootstrap should not."""
    rng = np.random.default_rng(seed)

    def stars(n, cells, eff_det, eff_per, host):
        d = fake_stars(n, rng, host)
        d["source_id"] = (cells.astype(np.int64) << 35) + np.arange(n)
        lp = 0.8 + 0.5 * (d.bp_rp - 1.0) + rng.normal(0, 0.25, n) + eff_per
        logit = 1.5 - 0.35 * (d.g - 10) + 1.2 * (d.bp_rp - 1.0) + eff_det
        det = rng.random(n) < 1 / (1 + np.exp(-logit))
        d["has_rot"] = det.astype(int)
        d["log_period"] = np.where(det, lp, np.nan)
        d["log_amp"] = np.where(det, -1.0 - 0.9 * (lp - 1.0) + rng.normal(0, .25, n), np.nan)
        return d
    lvl3 = 4 ** 9                                     # level-12 cells per level-3 pixel
    pid = np.repeat(np.arange(n_patch), per_patch)
    ed, ep = rng.normal(0, 0.6, n_patch), rng.normal(0, 0.05, n_patch)
    pool = stars(len(pid), pid * 3 * lvl3, ed[pid], ep[pid], False)
    hc = rng.integers(0, 40, n_host)                  # hosts clumped into 40 sky regions
    hd_, hp_ = rng.normal(0, 0.6, 40), rng.normal(0, 0.05, 40)
    hosts = stars(n_host, (700 + hc) * lvl3, hd_[hc], hp_[hc], True)
    hosts["source_id"] += 10 ** 6
    pool, hosts = hs.prepare(pool), hs.prepare(hosts)
    pl = hs.placebo(hosts, pool, k=k, n_trials=trials, n_perm=300, seed=seed)
    r = hs.analyze(hosts, pool, k=k, n_perm=500, seed=seed)
    print(f"E placebo, permutation p<0.05: det={pl['frac_p_det_lt_05']:.2f} "
          f"period={pl['frac_p_per_lt_05']:.2f} amp={pl['frac_p_amp_lt_05']:.2f}")
    print(f"E placebo, sky-cluster p<0.05: det={pl['rob_frac_p_det_lt_05']:.2f} "
          f"period={pl['rob_frac_p_per_lt_05']:.2f} amp={pl['rob_frac_p_amp_lt_05']:.2f}")
    print(f"E real-host null: d_logP {r['d_logP']:+.3f} perm p={r['p_per']:.3f} robust p={r['p_per_rob']:.3f}; "
          f"d_det {r['d_det']:+.3f} perm p={r['p_det']:.3f} robust p={r['p_det_rob']:.3f}")
    return pl, r


# ============================================================================
# v2 checks (docs/PLAN_v2.md, Sect. 11), run with:  python3 test_synthetic.py v2
#   F  H7: a planted rise of the activity index with companion light f is recovered
#      by D7 (top minus bottom tertile of f), and nothing is found when not planted;
#      also shows why H7 does not match on G (amendment 1)
#   G  H9: a planted deficit in the least significant orbits is recovered by D9
#   H  H8: on null data the stratified contrast D8 rejects in <= 10% of 25 trials
# All with a sky-region random effect on the index, as in scenario E.
# ============================================================================
import v2_stats as v2   # noqa: E402

SIGMA_ACT = 0.0095        # nm: star-to-star scatter of the index in v1


def _ridge_true(bp_rp):
    return 4.5 + 3.0 * (np.asarray(bp_rp) - 0.8)


def v2_stars(n, rng, cell_eff, host=False, id0=0, f=None):
    """FGK stars with an activity index.  f = light fraction of an unresolved companion
    (makes the system brighter by 2.5 log10(1 + f))."""
    bp = rng.uniform(0.6, 1.55, n)
    g = rng.uniform(6, 13, n)
    absg = _ridge_true(bp) + rng.normal(0, 0.15, n)
    if f is not None:
        absg = absg - 2.5 * np.log10(1 + f)
    cells = rng.integers(0, len(cell_eff), n)
    d = pd.DataFrame(dict(
        source_id=((cells.astype(np.int64) * 4 ** 9) << 35) + id0 + np.arange(n),
        ra=rng.uniform(0, 360, n), dec=np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
        g=g, bp_rp=bp, parallax=10 ** (-(g - absg - 10) / 5.0), plx_snr=50.0, ruwe=1.0,
        has_rot=0, log_period=np.nan, log_amp=np.nan))
    d["act"] = 0.02 + 0.01 * (bp - 1.0) + cell_eff[cells] + rng.normal(0, SIGMA_ACT, n)
    return d


def v2_pool(rng, n=60000, cell_sd=0.0015):
    eff = rng.normal(0, cell_sd, 400)
    pool = v2.add_logd(hs.prepare(v2_stars(n, rng, eff)))
    ridge, _ = v2.ms_ridge(pool)
    pool["dmg"] = v2.overluminosity(pool, ridge)
    return pool, eff, ridge


def v2_check_F(planted, seed):
    rng = np.random.default_rng(seed)
    pool, eff, ridge = v2_pool(rng)
    p7 = pool[np.abs(pool.dmg) < v2.SINGLE_BAND].reset_index(drop=True)
    f = rng.uniform(0, 1, 3000) ** 1.5
    h = v2_stars(3000, rng, eff, True, 10 ** 6, f)
    h["act"] += planted * f
    h = v2.add_logd(hs.prepare(h, ruwe_max=None))
    h["dmg"] = v2.overluminosity(h, ridge)
    h["f"] = v2.flux_ratio_from_dmg(h.dmg)          # estimated from the photometry, as in the run
    h["f_tert"] = v2.tertile_of(h.f, v2.tertile_edges(h.f))
    g = v2.matched_group(h, p7, v2.SCALES_H7, "act", 10)
    t = g["rows"].f_tert.to_numpy()
    r = v2.combo([v2.subgroup(g, t == 2), v2.subgroup(g, t == 0)], [1, -1], 500, seed)
    bot = v2.combo([v2.subgroup(g, t == 0)], [1], 500, seed + 1)
    # amendment 1: with G also matched, the most overluminous binaries lose their look-alikes
    with_g = v2.matched_group(h, p7, {**v2.SCALES_H7, "g_m": 0.25}, "act", 10)
    top = h.f_tert == 2
    frac = (top[g["sets"]["host_rows"]].sum() / top.sum(),
            top[with_g["sets"]["host_rows"]].sum() / top.sum() if with_g else 0.0)
    print(f"F planted {1000 * planted:+.1f} pm per unit f: D7 {1000 * r['est']:+.2f} "
          f"[{1000 * r['lo']:+.2f},{1000 * r['hi']:+.2f}] pm p={r['p']:.4f}; bottom tertile "
          f"{1000 * bot['est']:+.2f} [{1000 * bot['lo']:+.2f},{1000 * bot['hi']:+.2f}]; "
          f"top-tertile hosts matched: {frac[0]:.0%} (bp_rp, distance, latitude) vs {frac[1]:.0%} (+G)")
    return r, bot, frac


def v2_check_G(planted, seed):
    rng = np.random.default_rng(seed)
    pool, eff, ridge = v2_pool(rng)
    h = v2_stars(3000, rng, eff, True, 10 ** 6)
    h["orb_sig"] = np.exp(rng.normal(2.0, 0.6, len(h)))
    h["s_tert"] = v2.tertile_of(h.orb_sig, v2.tertile_edges(h.orb_sig))
    h.loc[h.s_tert == 0, "act"] += planted
    h = hs.prepare(h, ruwe_max=None)
    g = v2.matched_group(h, pool, hs.SCALES_BASE, "act", 10)
    t = g["rows"].s_tert.to_numpy()
    r = v2.combo([v2.subgroup(g, t == 0), v2.subgroup(g, t == 2)], [1, -1], 500, seed)
    print(f"G planted {1000 * planted:+.1f} pm in the low tertile: D9 {1000 * r['est']:+.2f} "
          f"[{1000 * r['lo']:+.2f},{1000 * r['hi']:+.2f}] pm p={r['p']:.4f}")
    return r


def v2_check_H(trials=25, seed=100):
    pvals, ests = [], []
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        pool, eff, _ = v2_pool(rng, n=50000)
        s = v2_stars(1200, rng, eff, True, 10 ** 6)
        s["orb_sig"] = np.exp(rng.normal(1.6, 0.5, len(s)))
        d = v2_stars(1500, rng, eff, True, 2 * 10 ** 6)
        d["orb_sig"] = np.exp(rng.normal(2.1, 0.6, len(d)))
        s, d = hs.prepare(s, ruwe_max=None), hs.prepare(d, ruwe_max=None)
        d = d[(d.orb_sig >= s.orb_sig.min()) & (d.orb_sig <= s.orb_sig.max())]
        gs = v2.matched_group(s, pool, hs.SCALES_BASE, "act", 10)
        gd = v2.matched_group(d, pool, hs.SCALES_BASE, "act", 10)
        G = v2.strata_contrast(gs, gd, "orb_sig", v2.tertile_edges(s.orb_sig), 30)
        r = v2.combo(G["subs"] + G["darks"], list(G["w"]) + list(-G["w"]), 300, seed + t)
        pvals.append(r["p"])
        ests.append(r["est"])
    rate = float(np.mean(np.array(pvals) < 0.05))
    print(f"H null D8: p<0.05 in {rate:.2f} of {trials} trials; mean {1000 * np.mean(ests):+.2f} pm "
          f"(sd {1000 * np.std(ests):.2f}); strata in the last trial {G['strata']}")
    return rate


def run_v2_checks():
    print("\n=== v2 checks (docs/PLAN_v2.md) ===")
    rF, botF, fracF = v2_check_F(0.004, seed=21)
    rF0, _, _ = v2_check_F(0.0, seed=22)
    rG = v2_check_G(-0.003, seed=23)
    rG0 = v2_check_G(0.0, seed=24)
    rateH = v2_check_H()
    assert rF["est"] > 0 and rF["p"] < 0.01, "F: planted companion-light trend missed"
    assert rF0["p"] > 0.01, "F: false positive on null data"
    assert fracF[0] > 0.8, "F: H7 matching loses the top-tertile hosts"
    assert rG["est"] < 0 and rG["p"] < 0.01, "G: planted significance-dependent deficit missed"
    assert rG0["p"] > 0.01, "G: false positive on null data"
    assert rateH <= 0.10, "H: stratified D8 rejects too often on null data"
    print("v2 CHECKS PASSED")


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "v2":
    run_v2_checks()
    raise SystemExit(0)

if __name__ == "__main__":
    rA, plA = scenario("A: effects present", 0.06, -0.10, seed=1)
    rB, plB = scenario("B: null", 0.0, 0.0, seed=2)
    rC, plC = scenario("C: slower rotators, no amplitude effect", 0.10, 0.0, seed=3)
    dr = dose_scenario()
    print("\n=== E: null with sky-correlated detection (scanning-law-like) ===")
    plE, rE = sky_scenario()

    assert rA["d_logP"] > 0.02 and rA["p_per"] < 0.01, "A: missed period shift"
    assert -0.15 < rA["d_logamp_fixP"] < -0.05 and rA["p_amp"] < 0.01, "A: missed amplitude shift"
    assert rB["p_per"] > 0.01 and rB["p_amp"] > 0.01 and abs(rB["d_logamp_fixP"]) < 0.04, "B: false positive"
    assert abs(rC["d_logamp_fixP"]) < 0.05, "C: period-matched amplitude should be ~0"
    assert rC["d_logamp_cmdonly"] < -0.04, "C: CMD-only matching should show the confound"
    for pl in (plA, plB, plC):
        assert max(pl["frac_p_det_lt_05"], pl["frac_p_per_lt_05"], pl["frac_p_amp_lt_05"]) < 0.2, \
            "placebo rejects too often"
    s_true = dr.loc[dr.term == "log_minP"].iloc[0]
    s_null = dr.loc[dr.term == "log_maxM"].iloc[0]
    assert s_true.hi < -0.03 and -0.14 < s_true.slope_per_SD < -0.06, "D: missed dose-response"
    assert s_null.lo < 0 < s_null.hi, "D: null covariate has nonzero slope"
    assert max(plE["rob_frac_p_det_lt_05"], plE["rob_frac_p_per_lt_05"]) <= 0.15, \
        "E: sky-cluster bootstrap still over-rejects"
    print("\nALL CHECKS PASSED")
    run_v2_checks()
