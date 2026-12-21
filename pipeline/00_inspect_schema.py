"""STEP 0 - checks that the Gaia DR4 / NASA Exoplanet Archive columns the pipeline
needs exist.  Retries automatically if the Gaia archive answers 503 (overloaded).

    python3 00_inspect_schema.py
"""
import pyvo
from safeio import emit, retry, tap_columns

GAIA = pyvo.dal.TAPService("https://gea.esac.esa.int/tap-server/tap")
NEA = pyvo.dal.TAPService("https://exoplanetarchive.ipac.caltech.edu/TAP")

NEEDED = ["source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "parallax",
          "parallax_over_error", "ruwe", "random_index"]

src = retry(lambda: tap_columns(GAIA, "gaiadr4.gaia_source"), "gaia_source columns")
emit(f"gaiadr4.gaia_source: {len(src)} columns")
for c in NEEDED:
    emit(f"  {'ok     ' if c in src else 'MISSING'} {c}")

rot = retry(lambda: tap_columns(GAIA, "gaiadr4.vari_rotation_modulation"), "rotation columns")
emit(f"\ngaiadr4.vari_rotation_modulation: {len(rot)} columns")
keep = [c for c in rot if "period" in c.lower() or "amp" in c.lower()
        or c.lower() in ("source_id", "a_fit", "a_perc")]
emit("period / amplitude-like columns:")
for c in keep:
    emit("  " + c)

nea = retry(lambda: tap_columns(NEA, "pscomppars", is_async=False), "NASA columns")
emit("\nNASA pscomppars Gaia id columns: " + ", ".join(c for c in nea if c.startswith("gaia_")))
for c in ["hostname", "discoverymethod", "pl_bmasse", "pl_rade", "pl_orbper"]:
    emit(f"  {'ok     ' if c in nea else 'MISSING'} {c}")
