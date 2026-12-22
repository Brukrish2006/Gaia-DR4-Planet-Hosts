"""End-to-end dry run of 12_activity_v2.py on fake input files (no internet needed).

    python3 test_v2_dryrun.py

Writes every input file 12 expects into a temporary folder (fake pool, activity index,
[M/H], candidate table, the v2 orbit and mass tables, schema and config), plants a
companion-light effect (+3 pm per unit flux ratio) and a -1 pm deficit for the substellar
hosts, runs step 0 and then the full run with few placebo trials and bootstrap resamples,
and checks that step0.log, verdict.md and results_v2.csv come out.  It tests the code
paths, not the science.
"""
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)
CELL_EFF = rng.normal(0, 0.0015, 400)


def stars(n, id0, f=None, bright=False):
    bp = rng.uniform(0.5, 1.7, n)
    g = rng.uniform(5.5 if bright else 6, 13, n)
    absg = 4.5 + 3.0 * (bp - 0.8) + rng.normal(0, 0.15, n)
    if f is not None:
        absg = absg - 2.5 * np.log10(1 + f)
    cells = rng.integers(0, 400, n)
    d = pd.DataFrame(dict(source_id=((cells.astype(np.int64) * 4 ** 9) << 35) + id0 + np.arange(n),
                          ra=rng.uniform(0, 360, n), dec=np.degrees(np.arcsin(rng.uniform(-1, 1, n))),
                          g=g, bp_rp=bp, parallax=10 ** (-(g - absg - 10) / 5.0), plx_snr=50.0, ruwe=1.0))
    lp = 1.2 + 0.4 * (bp - 1.0) + rng.normal(0, 0.2, n)
    d["has_rot"] = (rng.random(n) < 0.3).astype(int)
    d["log_period"] = np.where(d.has_rot == 1, lp, np.nan)
    d["log_amp"] = np.where(d.has_rot == 1, -2 + rng.normal(0, 0.2, n), np.nan)
    d["act"] = 0.02 + 0.01 * (bp - 1.0) - 0.004 * (lp - 1.2) + CELL_EFF[cells] + rng.normal(0, 0.0095, n)
    d["mh_gspspec"] = rng.normal(0, 0.2, n)
    d["mh_gspphot"] = d.mh_gspspec + rng.normal(0, 0.05, n)
    d["act_input"] = rng.choice(["ESP-CS", "GSP-Phot"], n)
    return d


def main():
    tmp = tempfile.mkdtemp(prefix="v2dry_")
    w = lambda name, df: df.to_csv(os.path.join(tmp, name), index=False)   # noqa: E731

    pool = stars(40000, 0)
    w("controls.csv", pool[["source_id", "ra", "dec", "g", "bp_rp", "parallax", "plx_snr", "ruwe",
                            "has_rot", "log_period", "log_amp"]])
    w("rot_tiers.csv", pool[["source_id"]].assign(tier=np.where(pool.has_rot == 1, "Gold", "NoPeriod")))
    w("hosts.csv", stars(300, 9 * 10 ** 6)[["source_id"]])

    # astrometric candidates: substellar (dark) companions, quieter by 1 pm
    cand = stars(1500, 10 ** 6, f=np.zeros(1500))
    cand["act"] -= 0.001
    cand["exoplanet_candidate_hrd_proba"] = rng.uniform(0, 1, len(cand))
    cand["lowmass_candidate_hrd_proba"] = np.clip(cand.exoplanet_candidate_hrd_proba + 0.3, 0, 1)
    w("astro_cands_raw.csv", pd.DataFrame(dict(source_id=cand.source_id,
                                               solution_type=rng.choice(["Orbital", "AstroSpectroSB1", "SB1"], len(cand), p=[.7, .2, .1]),
                                               origin=rng.choice(["ExoProba", "Other"], len(cand)),
                                               flag_young=(rng.random(len(cand)) < 0.03).astype(int))))
    w("astro_hosts.csv", cand[["source_id", "ra", "dec", "g", "bp_rp", "parallax", "plx_snr", "ruwe",
                               "has_rot", "log_period", "log_amp"]])
    w("v2_cand_orbits.csv", pd.DataFrame(dict(source_id=cand.source_id, soltype="Orbital",
                                              orb_period=rng.uniform(100, 1500, len(cand)),
                                              orb_sig=np.exp(rng.normal(1.8, 0.5, len(cand))))))
    w("v2_cand_masses.csv", pd.DataFrame(dict(source_id=cand.source_id, combination_method="Orbital+M1",
                                              m1=0.9, m2_lower=rng.uniform(0.001, 0.07, len(cand)),
                                              m2_upper=rng.uniform(0.1, 0.9, len(cand)),
                                              exoplanet_candidate_hrd_proba=cand.exoplanet_candidate_hrd_proba,
                                              lowmass_candidate_hrd_proba=cand.lowmass_candidate_hrd_proba)))

    # all astrometric orbits: stellar companions with light fraction f; index rises 3 pm per unit f
    m2 = rng.uniform(0.08, 0.9, 6000)
    f = np.clip((m2 / 0.9) ** 4, 0, 1)
    orb = stars(6000, 3 * 10 ** 6, f=f)
    orb["act"] += 0.003 * f
    orb["soltype"] = rng.choice(["Orbital", "AstroSpectroSB1", "OrbitalTargetedSearch"], len(orb))
    orb["orb_period"] = rng.uniform(5, 1500, len(orb))
    orb["orb_sig"] = np.exp(rng.normal(2.4, 0.6, len(orb)))
    orb["act_err"] = 0.001
    w("v2_orbits.csv", orb[["source_id", "soltype", "orb_period", "orb_sig", "ra", "dec", "g", "bp_rp",
                            "parallax", "plx_snr", "ruwe", "act", "act_err", "act_input", "mh_gspspec", "mh_gspphot"]])
    w("v2_orbit_masses.csv", pd.DataFrame(dict(source_id=orb.source_id, combination_method="Orbital+M1",
                                               m1=0.9, m2_lower=m2 * 0.8, m2_upper=m2 * 1.2)))

    allstars = pd.concat([pool, cand], ignore_index=True)
    w("activity.csv", allstars[["source_id", "act", "act_input"]].assign(act_err=0.001))
    w("metallicity.csv", allstars[["source_id", "mh_gspspec", "mh_gspphot"]])
    w("v2_schema.csv", pd.DataFrame(dict(
        table_name=["gaiadr4.nss_masses"] * 4 + ["gaiadr4.nss_two_body_orbit"],
        column_name=["m1", "m2_lower", "m2_upper", "fluxratio_upper", "significance"],
        unit=["solMass", "solMass", "solMass", "", ""],
        description=["primary mass", "secondary mass, lower limit", "secondary mass, upper limit",
                     "flux ratio upper limit", "significance of the solution"])))
    json.dump(dict(orbit_table="gaiadr4.nss_two_body_orbit", mass_table="gaiadr4.nss_masses",
                   act_table="gaiadr4.ap_emission", sol_col="nss_solution_type", orbit_has_solution_id=False,
                   mass_cols=["combination_method", "m1", "m2_lower", "m2_upper"], rprime_col="",
                   mh_tables={"mh_gspspec": "gaiadr4.astrophysical_parameters"}),
              open(os.path.join(tmp, "v2_fetch_config.json"), "w"))

    env = {**os.environ, "PYTHONPATH": HERE}
    script = os.path.join(HERE, "12_activity_v2.py")
    r0 = subprocess.run([sys.executable, script], cwd=tmp, env=env, capture_output=True, text=True)
    print(r0.stdout[-2500:], r0.stderr[-2500:])
    assert r0.returncode == 0 and os.path.exists(os.path.join(tmp, "v2_out", "step0.log")), "step 0 failed"
    assert not os.path.exists(os.path.join(tmp, "v2_out", "verdict.md")), "step 0 must stop before the tests"
    r1 = subprocess.run([sys.executable, script, "--run", "--placebo", "10", "--boot", "200"],
                        cwd=tmp, env=env, capture_output=True, text=True)
    print(r1.stdout[-6000:], r1.stderr[-3000:])
    assert r1.returncode == 0, "run failed"
    for f_ in ("verdict.md", "results_v2.csv"):
        assert os.path.exists(os.path.join(tmp, "v2_out", f_)), f"missing {f_}"
    res = pd.read_csv(os.path.join(tmp, "v2_out", "results_v2.csv"))
    d7 = res.loc[res.name.str.startswith("H7 D7"), "est_nm"].iloc[0]
    assert d7 > 0, "planted companion-light effect not seen in the dry run"
    print(f"\nDRY RUN PASSED ({tmp})")


if __name__ == "__main__":
    main()
