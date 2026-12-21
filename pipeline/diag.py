import numpy as np, pandas as pd, pyvo
from safeio import tap_async, emit
g = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")


def cell(v):
    if v is None or v is np.ma.masked:
        return None
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, (str, int, float, np.integer, np.floating)):
        return v
    try:
        return "|".join(str(x.decode() if isinstance(x, bytes) else x) for x in np.ravel(v))
    except Exception:
        return str(v)


def frame(t, cols=None):
    return pd.DataFrame({c: [cell(v) for v in t[c]] for c in (cols or t.colnames)})


# 1. what is in hosts.csv
h = pd.read_csv("hosts.csv")
emit("hosts.csv columns: " + ", ".join(h.columns))
bad = h[(h.has_rot == 1) & h.log_period.isna()]
emit(f"hosts with rotation entry but no period: {len(bad)}; of these with amplitude: {bad.log_amp.notna().sum()}")
c = pd.read_csv("controls.csv", usecols=["source_id", "has_rot", "log_period"])
cbad = c[(c.has_rot == 1) & c.log_period.isna()]
good = h[(h.has_rot == 1) & h.log_period.notna()]

# 2. the archive's own rotation rows for a few of each
ids = list(bad.source_id.head(6)) + list(cbad.source_id.head(4)) + list(good.source_id.head(3))
t = tap_async(g, "SELECT * FROM gaiadr4.vari_rotation_modulation WHERE source_id IN ("
              + ",".join(map(str, ids)) + ")", raw=True)
show = [x for x in t.colnames if x == "source_id" or (
    any(k in x for k in ("period", "amplitude")) and not any(k in x for k in ("segment", "error", "fap")))]
emit(f"rotation rows returned: {len(t)} for {len(ids)} ids (6 bad hosts, 4 bad controls, 3 good hosts)")
emit(frame(t, show).to_string(index=False, max_colwidth=14))

# 3. candidate table again, keeping text columns
ct = tap_async(g, "SELECT * FROM gaiadr4.gaia_exoplanet_candidates", timeout=900, raw=True)
cf = frame(ct)
cf.to_csv("astro_cands_raw.csv", index=False)
emit(f"candidate table: {len(cf)} rows, {cf.source_id.nunique()} stars; saved astro_cands_raw.csv")
for col in ("origin", "solution_type", "known_system"):
    if col in cf:
        vc = cf[col].astype(str).str[:40].value_counts().head(12)
        emit(f"--- {col} ---")
        emit(vc.to_string())
