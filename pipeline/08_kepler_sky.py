"""STEP 8 - is the Kepler-field host signal real, or a sky-position effect?
(exploratory, 21 Dec 2026).  Needs kepler_controls.csv from 07.

    nohup python3 -u 08_kepler_sky.py > kepler_sky.log 2>&1 &

Three comparisons for hosts inside the Kepler box:
  A  hosts vs ALL-SKY controls          (what 02_analyze.py did)
  B  hosts vs KEPLER-FIELD controls     (sky-matched: same scanning pattern, crowding)
  C  'sky null': ordinary Kepler-field stars, chosen to look like the hosts, vs
     ALL-SKY controls.  If C shows the same offset as A, A is a sky-position effect.
Plus a placebo for B.  Sky clusters for the bootstrap are HEALPix level 5 (~3.4 deg2),
because everything here lies inside one ~300 deg2 region.
"""
import os
import numpy as np
import pandas as pd
import hostvar_stats as hs
from safeio import emit

K, N_PERM, N_PLACEBO, N_SKYNULL = 10, 2000, 100, 30
KEPLER_BOX = (279.0, 302.0, 36.0, 53.0)
hs.CLUSTER_LEVEL = 5


def load(p):
    return pd.read_csv(p) if os.path.exists(p) else None


hosts = pd.read_csv("hosts.csv")
cands = load("astro_cands_raw.csv")
astro = load("astro_hosts.csv")
excl = set(hosts.source_id) | (set(cands.source_id) if cands is not None else set()) | \
       (set(astro.source_id) if astro is not None else set())
pool_all = pd.concat([load(f) for f in ("controls.csv", "controls_bright.csv") if os.path.exists(f)])
pool_all = hs.prepare(pool_all.drop_duplicates("source_id")[lambda d: ~d.source_id.isin(excl)]).reset_index(drop=True)
pool_kep = hs.prepare(pd.read_csv("kepler_controls.csv")[lambda d: ~d.source_id.isin(excl)]).reset_index(drop=True)

H = hs.prepare(hosts)
ra0, ra1, de0, de1 = KEPLER_BOX
H = H[(H.ra > ra0) & (H.ra < ra1) & (H.dec > de0) & (H.dec < de1)]
hj = H.hot_jup.fillna(0) == 1
samples = {"Kepler-box hosts, no hot Jupiter": H[~hj], "Kepler-box hot-Jupiter hosts": H[hj],
           "Kepler-box hosts, all": H}
emit(f"Kepler-box hosts {len(H)} (with a period {int(H.has_rot.sum())}); all-sky controls {len(pool_all)}; "
     f"Kepler-field controls {len(pool_kep)} (with a period {int(pool_kep.has_rot.sum())})")


def line(tag, r):
    emit(f"  {tag}: PERIOD(det-matched) {r['d_logP_dm']:+.3f} [{r['d_logP_dm_lo_rob']:+.3f},{r['d_logP_dm_hi_rob']:+.3f}]"
         f" p={r['p_logP_dm_rob']:.4f} | AMP {r['d_amp_dm']:+.3f} [{r['d_amp_dm_lo_rob']:+.3f},"
         f"{r['d_amp_dm_hi_rob']:+.3f}] p={r['p_amp_dm_rob']:.4f} | n={r['n_detmatch']}")
    emit(f"     DETECT host {r['host_det_frac']:.3f} vs ctrl {r['ctrl_det_frac']:.3f} "
         f"d={r['d_det']:+.3f} [{r['d_det_lo_rob']:+.3f},{r['d_det_hi_rob']:+.3f}] (matched {r['n_matched']}/{r['n_hosts']})")


rows = []
for name, h in samples.items():
    if len(h) < 20:
        continue
    emit(f"\n{name} ({len(h)})")
    for tag, pool in [("A vs all-sky controls     ", pool_all), ("B vs Kepler-field controls", pool_kep)]:
        r = hs.analyze(h.reset_index(drop=True), pool, k=K, n_perm=N_PERM)
        line(tag, r)
        r.update(sample=name, comparison=tag.strip())
        rows.append(r)

# C: sky null - Kepler-field look-alikes of the hosts, compared with all-sky controls
emit(f"\nC  SKY NULL: ordinary Kepler-field stars that look like the hosts, vs all-sky controls "
     f"({N_SKYNULL} draws)")
prim = samples["Kepler-box hosts, no hot Jupiter"].reset_index(drop=True)
s = hs.build_sets(prim, pool_kep, K, hs.SCALES_BASE, [])
rng = np.random.default_rng(3)
out = []
for t in range(N_SKYNULL):
    pick = np.unique(s["pool_idx"][np.arange(len(s["pool_idx"])), rng.integers(0, K, len(s["pool_idx"]))])
    fake = pool_kep.iloc[pick].reset_index(drop=True)
    r = hs.analyze(fake, pool_all, k=K, n_perm=300, seed=t)
    out.append((r["d_logP_dm"], r["d_amp_dm"], r["d_det"], r["n_detmatch"]))
o = pd.DataFrame(out, columns=["d_logP", "d_amp", "d_det", "n"])
emit(f"  Kepler-field look-alikes vs all-sky: d_logP mean {o.d_logP.mean():+.3f} (sd {o.d_logP.std():.3f}), "
     f"d_amp mean {o.d_amp.mean():+.3f} (sd {o.d_amp.std():.3f}), d_det mean {o.d_det.mean():+.4f}, n~{o.n.mean():.0f}")
emit("  -> if these match comparison A, the all-sky offsets for Kepler hosts are a sky-position effect")

emit(f"\nPLACEBO for B (Kepler-field look-alikes posing as hosts, vs other Kepler-field stars; {N_PLACEBO} trials):")
pl = hs.placebo(prim, pool_kep, k=K, n_trials=N_PLACEBO, n_perm=300)
emit(f"  det-matched: robust p<0.05 period {pl['rob_frac_p_logP_dm_lt_05']:.2f}, amp {pl['rob_frac_p_amp_dm_lt_05']:.2f};"
     f" mean d_logP {pl['mean_d_logP_dm']:+.4f} (sd {pl['sd_d_logP_dm']:.4f}),"
     f" mean d_amp {pl['mean_d_amp_dm']:+.4f} (sd {pl['sd_d_amp_dm']:.4f})")
emit(f"  detection: robust p<0.05 {pl['rob_frac_p_det_lt_05']:.2f}, mean d_det {pl['mean_d_det']:+.4f}")
pd.DataFrame(rows).to_csv("kepler_sky_results.csv", index=False)
o.to_csv("kepler_sky_null.csv", index=False)
emit("wrote kepler_sky_results.csv, kepler_sky_null.csv")
