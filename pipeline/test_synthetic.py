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
