"""STEP 7 - control stars from the Kepler field itself (sky-matched controls).
About half of the NASA hosts sit in the Kepler field, where Gaia's scanning pattern
and crowding differ from the random sky patches the other controls come from.
This fetches ordinary stars from the same box of sky, with the same cuts.

    nohup python3 -u 07_fetch_kepler_controls.py > kepler_fetch.log 2>&1 &

Resumable (finished sky pixels are cached in kep_parts/).  Runs N_WORKERS archive
queries at a time.  Writes kepler_controls.csv in the same format as controls.csv.
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import pyvo
from safeio import emit, retry, tap_async, split_on_timeout
from hostvar_stats import ang2pix_nest

KEPLER_BOX = (279.0, 302.0, 36.0, 53.0)    # same box as 02_analyze.py
N_WORKERS = 4                               # simultaneous archive queries (be gentle)
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap"
SRC, ROT = "gaiadr4.gaia_source", "gaiadr4.vari_rotation_modulation"
PERIOD_COL, AMP_COL = "best_rotation_period", "mean_fit_amplitude"
GMAX, RUWE_MAX, PLX_SNR_MIN = 17.6, 1.4, 10       # identical to 01_fetch.py
QUALITY = (f"g.phot_g_mean_mag < {GMAX} AND g.parallax_over_error > {PLX_SNR_MIN} "
           f"AND g.ruwe < {RUWE_MAX}")
SELECT = f"""
SELECT g.source_id, g.ra, g.dec, g.phot_g_mean_mag AS gmag, g.bp_rp,
       g.parallax, g.parallax_over_error AS plx_snr, g.ruwe,
       r.{PERIOD_COL} AS period, r.{AMP_COL} AS amp
FROM {SRC} AS g
LEFT OUTER JOIN {ROT} AS r ON g.source_id = r.source_id
WHERE {{where}}
"""
CELL = 2 ** 35            # source_id units per level-12 HEALPix cell
PER6 = 4 ** 6             # level-12 cells per level-6 pixel


def tidy(df):
    df = df.rename(columns={"gmag": "g"}).drop_duplicates("source_id")
    df["has_rot"] = (df.period.notna() & np.isfinite(df.period)).astype(int)
    amp = pd.to_numeric(df.amp, errors="coerce")
    per = pd.to_numeric(df.period, errors="coerce")
    df["log_amp"] = np.where((df.has_rot == 1) & (amp > 0), np.log10(amp.where(amp > 0)), np.nan)
    df["log_period"] = np.where((df.has_rot == 1) & (per > 0), np.log10(per.where(per > 0)), np.nan)
    return df.drop(columns=["period", "amp"])


ra0, ra1, de0, de1 = KEPLER_BOX
ra, dec = np.meshgrid(np.arange(ra0, ra1, 0.05), np.arange(de0, de1, 0.05))
pixels = np.unique(ang2pix_nest(6, ra.ravel(), dec.ravel()))
os.makedirs("kep_parts", exist_ok=True)
todo = [int(p) for p in pixels if not os.path.exists(f"kep_parts/px_{p}.csv")]
emit(f"Kepler box: {len(pixels)} sky pixels (~0.84 deg2 each); {len(todo)} still to fetch, "
     f"{N_WORKERS} at a time")


def one(p):
    gaia = pyvo.dal.TAPService(GAIA_TAP)        # one client per thread

    def fetch(lo, hi):
        w = f"g.source_id >= {lo * CELL} AND g.source_id < {hi * CELL} AND {QUALITY}"
        return tap_async(gaia, SELECT.format(where=w), timeout=300)
    df = retry(lambda: split_on_timeout(fetch, p * PER6, (p + 1) * PER6, min_width=256),
               f"Kepler pixel {p}")
    df.to_csv(f"kep_parts/px_{p}.csv", index=False)
    return p, len(df)


done = 0
with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
    futs = [ex.submit(one, p) for p in todo]
    for f in as_completed(futs):
        p, n = f.result()
        done += 1
        if done % 10 == 0 or done == len(todo):
            emit(f"  {done}/{len(todo)} pixels fetched (last: {n} stars)")

kc = tidy(pd.concat([pd.read_csv(f"kep_parts/px_{p}.csv") for p in pixels], ignore_index=True))
inbox = (kc.ra > ra0) & (kc.ra < ra1) & (kc.dec > de0) & (kc.dec < de1)
kc = kc[inbox]
kc.to_csv("kepler_controls.csv", index=False)
emit(f"kepler_controls.csv: {len(kc)} stars in the Kepler box, "
     f"rotation-detection fraction {kc.has_rot.mean():.3f}")
emit("DONE")
