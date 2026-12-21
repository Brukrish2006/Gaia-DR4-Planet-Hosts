"""Is the DR4 rotation table treating known planet hosts differently from field stars?
Compares the QUALITY of detected rotation periods (false-alarm probability, number
of valid segments, tier, amplitude) between hosts and CMD-matched controls, and
checks hot-Jupiter hosts' periods against their planets' orbital periods.
Reads local files and makes a few small archive queries (~10)."""
import numpy as np
import pandas as pd
import pyvo
import hostvar_stats as hs
from safeio import emit, retry, tap_async

rng = np.random.default_rng(0)
hosts = pd.read_csv("hosts.csv")
pool = pd.concat([pd.read_csv("controls.csv"), pd.read_csv("controls_bright.csv")]).drop_duplicates("source_id")
tiers = pd.read_csv("rot_tiers.csv")
pool = pool[~pool.source_id.isin(hosts.source_id)]
H, P = hs.prepare(hosts), hs.prepare(pool).reset_index(drop=True)
hd = H[H.has_rot == 1].reset_index(drop=True)
pdet = P[P.has_rot == 1].reset_index(drop=True)
s = hs.build_sets(hd, pdet, 10, hs.SCALES_BASE, ["log_period"])
emit(f"hosts with a real period: {len(hd)}; matched to 10 detected look-alikes: {s['n_matched']}")
hid = hd.source_id.to_numpy()[s["host_rows"]]
cid = pdet.source_id.to_numpy()[s["pool_idx"]]
ids = sorted(set(hid) | set(cid.ravel()))
g = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")
parts = []
for i in range(0, len(ids), 500):
    q = ("SELECT source_id, best_rotation_period_fap AS fap, max_phase_coverage AS cov "
         "FROM gaiadr4.vari_rotation_modulation WHERE source_id IN ("
         + ",".join(map(str, ids[i:i + 500])) + ")")
    parts.append(retry(lambda: tap_async(g, q, timeout=300), f"quality chunk {i // 500 + 1}"))
qa = pd.concat(parts).merge(tiers[["source_id", "nv", "tier"]], on="source_id", how="left")
qa = qa.merge(pd.concat([H, P])[["source_id", "log_amp", "log_period"]].drop_duplicates("source_id"),
              on="source_id", how="left")
qa["log_fap"] = np.log10(qa.fap.clip(lower=1e-30))
qa["gold_silver"] = qa.tier.isin(["Gold", "Silver"]).astype(float)
qa = qa.set_index("source_id")


def compare(label, hmask):
    hh, cc = hid[hmask], cid[hmask]
    emit(f"--- {label}: {len(hh)} hosts vs their matched detected controls ---")
    for col in ["log_period", "log_fap", "nv", "gold_silver", "log_amp", "cov"]:
        hv = qa[col].reindex(hh).to_numpy(float)
        cv = qa[col].reindex(cc.ravel()).to_numpy(float).reshape(cc.shape)
        d = hv - np.nanmean(cv, axis=1)
        d = d[np.isfinite(d)]
        if len(d) < 5:
            continue
        boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        emit(f"  {col:12s} host median {np.nanmedian(hv):8.3f}  ctrl median {np.nanmedian(cv):8.3f}"
             f"  mean diff {d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f},{np.percentile(boot, 97.5):+.3f}]")


hj = hd.hot_jup.fillna(0).to_numpy()[s["host_rows"]] == 1
compare("all hosts", np.ones(len(hid), bool))
compare("hot-Jupiter hosts", hj)
compare("other hosts", ~hj)

# hot Jupiters: is the 'rotation' period really the planet's orbit?
x = hd[hd.hot_jup == 1]
r = 10 ** x.log_period / 10 ** x.log_minP
emit(f"--- hot-Jupiter hosts with a period: {len(x)}; P_rot/P_orb median {np.nanmedian(r):.2f} ---")
for k, lo, hi in [("~P_orb", 0.9, 1.1), ("~2 P_orb", 1.8, 2.2), ("~P_orb/2", 0.45, 0.55), ("> 5 P_orb", 5, 1e9)]:
    emit(f"  fraction {k}: {((r > lo) & (r < hi)).mean():.2f}")
