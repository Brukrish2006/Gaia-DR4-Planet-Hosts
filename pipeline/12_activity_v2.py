"""STEP 12 (v2) - the tests of docs/PLAN_v2.md.  Needs the v1 files (controls*.csv,
activity.csv, metallicity.csv, hosts.csv, astro_hosts.csv, astro_cands_raw.csv; rot_tiers.csv
for one secondary outcome) and the v2 files from 11_fetch_v2.py.

    python3 12_activity_v2.py
        step 0 only (catalogue columns and sample sizes; no host activity values are
        used): writes v2_out/step0.log and v2_out/step0.json, then STOPS.
        Read step0.log before going on (plan, Sect. 2).
    nohup python3 -u 12_activity_v2.py --run > activity_v2.log 2>&1 &
        the single run of the frozen plan: H7, H8, H9, placebos, [M/H] check, Holm,
        v2_out/verdict.md (written before any secondary analysis), then the secondary
        outcomes.  Results table: v2_out/results_v2.csv.

--placebo and --boot exist only for quick tests on fake data; the real run uses the
defaults fixed in the plan (100 placebo trials, 1,000 bootstrap resamples).
"""
import argparse
import json
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import hostvar_stats as hs
import v2_stats as v2
from safeio import emit

# ----------------------------- CONFIG --------------------------------------
K = 10
M2_TO_MSUN = None        # None = from the unit in v2_schema.csv (step 0a); set by hand if unknown
P_LOW_MIN, P_EXO_MIN = 0.5, 0.5
DARK_M2 = (0.08, 0.30)   # S-dark: dark-companion mass m2_lower in M_sun
RIDGE_MAX_PC = 200       # main-sequence ridge from pool stars within this distance (amendment 8)
PLACEBO_FRAC = 0.10      # placebo hosts per trial: at most this share of the look-alike pool (amendment 9)
H8_MIN_DARK = 100        # fewer matched S-dark hosts: H8 reported as underpowered
STRATUM_MIN = 30         # S-dark hosts per significance stratum before merging
R2_VALUE = -0.00082      # v1 lightest-tertile result (nm), for the last row of the outcome table
SHORT_P = 10.0           # days, H7 secondary split
# ---------------------------------------------------------------------------

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="store_true", help="run the tests (after reading step0.log)")
ap.add_argument("--placebo", type=int, default=100)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--out", default="v2_out")
args = ap.parse_args()
OUT = args.out
os.makedirs(OUT, exist_ok=True)
NB, NB_PL, NB_SEC = args.boot, max(100, args.boot // 3), max(200, args.boot // 2)


def load(p, **kw):
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def need(p):
    if not os.path.exists(p):
        sys.exit(f"missing {p}: run the earlier steps first")
    return pd.read_csv(p)


def is_astrometric(st):
    st = pd.Series(st).fillna("").astype(str)
    return (st.str.contains("Orbital") | st.str.contains("AstroSpectroSB1")).to_numpy()


def truthy(s):
    s = pd.Series(s)
    num = pd.to_numeric(s, errors="coerce")
    txt = s.astype(str).str.strip().str.lower().isin(["true", "t", "yes", "y"])
    return ((num.fillna(0) > 0) | txt).to_numpy()


def one_mass_row(m):
    """Several mass rows per star (combination methods): keep one per star - the row with
    the highest planet probability (as v1 did for the candidates), then one with an
    m2_lower, preferring an astrometric (Orbital) combination."""
    if m is None or not len(m):
        return m
    m = m.copy()
    key = []
    if "exoplanet_candidate_hrd_proba" in m:
        m["_p"] = -pd.to_numeric(m.exoplanet_candidate_hrd_proba, errors="coerce").fillna(-1)
        key.append("_p")
    if "m2_lower" in m:
        m["_m"] = pd.to_numeric(m.m2_lower, errors="coerce").isna()
        key.append("_m")
    if "combination_method" in m:
        m["_c"] = ~m.combination_method.astype(str).str.contains("Orbital")
        key.append("_c")
    m = m.sort_values(key, kind="stable") if key else m
    return m.drop_duplicates("source_id").drop(columns=[c for c in ("_p", "_m", "_c") if c in m])


def best_orbit(o):
    """Astrometric solutions only; one per star (the most significant)."""
    o = o[is_astrometric(o.soltype)].copy()
    o["orb_sig"] = pd.to_numeric(o.orb_sig, errors="coerce")
    return o.sort_values("orb_sig", ascending=False).drop_duplicates("source_id")


# ============================== load =========================================
cfg = json.load(open("v2_fetch_config.json")) if os.path.exists("v2_fetch_config.json") else \
    sys.exit("missing v2_fetch_config.json: run 11_fetch_v2.py first")
schema = need("v2_schema.csv").fillna("")
act = need("activity.csv")
act = act[["source_id", "act"] + [c for c in ("act_input",) if c in act]]
mh = load("metallicity.csv")
MH = [c for c in ("mh_gspspec", "mh_gspphot") if mh is not None and c in mh]
cands = need("astro_cands_raw.csv")
astro_raw = need("astro_hosts.csv")
cmass = one_mass_row(load("v2_cand_masses.csv"))
if cmass is None or not len(cmass):
    cmass = one_mass_row(load("astro_props.csv"))
corb = load("v2_cand_orbits.csv")
orbs = need("v2_orbits.csv")
omass = one_mass_row(load("v2_orbit_masses.csv"))
rprime = load("v2_rprime.csv")

excl = set(cands.source_id.dropna().astype("int64")) | set(astro_raw.source_id) | set(orbs.source_id)
if os.path.exists("hosts.csv"):
    excl |= set(pd.read_csv("hosts.csv", usecols=["source_id"]).source_id)
if corb is not None:
    excl |= set(corb.source_id)
pool_raw = pd.concat([load(f) for f in ("controls.csv", "controls_bright.csv") if os.path.exists(f)])
pool_raw = pool_raw.drop_duplicates("source_id")
POOL_ALL = hs.prepare(pool_raw)                       # RUWE < 1.4, as v1
ridge, ridge_tab = v2.ms_ridge(POOL_ALL[1000.0 / POOL_ALL.parallax < RIDGE_MAX_PC])


def attach(df, own_act=False):
    d = df
    if not own_act:
        d = d.merge(act, on="source_id", how="inner")
    if mh is not None and not own_act:
        d = d.merge(mh[["source_id"] + MH], on="source_id", how="left")
    if rprime is not None and "act_rp" not in d:
        d = d.merge(rprime[["source_id", "act_rp"]].drop_duplicates("source_id"), on="source_id", how="left")
    d = v2.add_logd(d)
    d["dmg"] = v2.overluminosity(d, ridge)
    return d.reset_index(drop=True)


P = attach(POOL_ALL[~POOL_ALL.source_id.isin(excl)])           # v1 look-alike pool (H8, H9)
P7 = P[np.abs(P.dmg) < v2.SINGLE_BAND].reset_index(drop=True)  # single main-sequence stars (H7)
fgk = lambda d: (d.bp_rp >= v2.FGK[0]) & (d.bp_rp <= v2.FGK[1])  # noqa: E731

# ---- candidate hosts (S-sub, S-pl) ----
A = attach(hs.prepare(astro_raw, ruwe_max=None))
st = cands.solution_type if "solution_type" in cands else cands.get("nss_solution_type", pd.Series(dtype=str))
ast_ids = set(cands.source_id[is_astrometric(st)].astype("int64"))
A = A[A.source_id.isin(ast_ids)]
if cmass is not None:
    A = A.merge(cmass.drop(columns=[c for c in ("solution_id",) if c in cmass]), on="source_id", how="left")
sig_src = "none"
if corb is not None and len(corb):
    A = A.merge(best_orbit(corb)[["source_id", "orb_sig", "orb_period", "soltype"]], on="source_id", how="left")
    sig_src = f"{cfg['orbit_table']}.significance"
if ("orb_sig" not in A or A.orb_sig.isna().all()) and "significance" in cands:
    s = cands[["source_id", "significance"]].rename(columns={"significance": "orb_sig"})
    s = s.sort_values("orb_sig", ascending=False).drop_duplicates("source_id")
    A = A.drop(columns=[c for c in ("orb_sig",) if c in A]).merge(s, on="source_id", how="left")
    sig_src = "candidate table, significance"
if "soltype" not in A:
    A = A.merge(cands[["source_id"]].assign(soltype=st.astype(str)).drop_duplicates("source_id"),
                on="source_id", how="left")
for c in ("orb_sig", "orb_period"):
    if c not in A:
        A[c] = np.nan
if "lowmass_candidate_hrd_proba" not in A:
    sys.exit("no lowmass_candidate_hrd_proba for the candidate hosts (v2_cand_masses.csv / astro_props.csv): "
             "S-sub cannot be defined")
young_cols = [c for c in cands.columns if re.search("young", c, re.I)]
young_ids = set()
for c in young_cols:
    young_ids |= set(cands.source_id[truthy(cands[c])].astype("int64"))

# ---- all FGK astrometric-orbit stars (S-dark, S-lum) ----
O = best_orbit(orbs)
for c, v in (("has_rot", 0), ("log_period", np.nan), ("log_amp", np.nan)):
    O[c] = v
O = attach(hs.prepare(O, ruwe_max=None), own_act=True)
if omass is not None:
    O = O.merge(omass.drop(columns=[c for c in ("solution_id",) if c in omass]), on="source_id", how="left")


# ============================== step 0 =======================================
lines0 = []


def log0(t=""):
    emit(t)
    lines0.append(str(t))


def unit_of(col):
    r = schema[(schema.table_name == cfg["mass_table"]) & (schema.column_name == col)]
    return (r.unit.iloc[0], r.description.iloc[0]) if len(r) else (None, None)


log0("STEP 0 (plan Sect. 2) - catalogue columns only; no host activity values are used")
log0(f"tables: orbit {cfg['orbit_table']}, masses {cfg['mass_table']}, activity {cfg['act_table']}")
log0("\n0a. units and meaning of the mass columns")
for c in ("m1", "m2_lower", "m2_upper", "m2", "fluxratio", "fluxratio_lower", "fluxratio_upper"):
    u, dsc = unit_of(c)
    if u is not None:
        log0(f"  {c:16s} unit '{u}'  {dsc[:150]}")
u2, _ = unit_of("m2_lower")
factor = M2_TO_MSUN if M2_TO_MSUN is not None else v2.mass_to_msun(u2)
log0(f"  -> m2 in M_sun = catalogue value x {factor}" if factor else
     f"  -> unit '{u2}' not recognised: set M2_TO_MSUN in CONFIG before --run")
if factor:
    log0(f"  v1 m2_upper tertile edges 0.398 and 0.96 (catalogue units) = "
         f"{0.398 * factor:.4g} and {0.96 * factor:.4g} M_sun")
log0(f"  flux-ratio column in the mass table: {'yes' if 'fluxratio' in cfg['mass_cols'] else 'no'}")

log0("\n0b. does m2_upper track the primary?")
rho_b = np.nan
if "m2_upper" in A:
    ref = "m1" if "m1" in A and A.m1.notna().sum() > 20 else "bp_rp"
    ok = A.m2_upper.notna() & A[ref].notna()
    if ok.sum() > 20:
        rho_b = spearmanr(A.m2_upper[ok], A[ref][ok]).correlation
    log0(f"  Spearman rho(m2_upper, {ref}) = {rho_b:+.3f} over {int(ok.sum())} astrometric hosts"
         + ("  -> |rho| > 0.5: the v1 tertiles partly sorted stars by primary type; companion-mass bins "
            "in v2 use q_up = m2_upper / m1" if abs(rho_b) > 0.5 else ""))
else:
    log0("  m2_upper not available")

log0("\n0c. detection significance of the orbit")
log0(f"  source: {sig_src}; finite for {int(A.orb_sig.notna().sum()) if 'orb_sig' in A else 0} of "
     f"{len(A)} astrometric candidate hosts and {int(O.orb_sig.notna().sum())} of {len(O)} orbit stars")
desc = schema[(schema.table_name == cfg["orbit_table"]) & (schema.column_name == "significance")]
if len(desc):
    log0(f"  significance: {desc.description.iloc[0][:160]}")

log0("\n0d. photosphere-corrected index")
has_rp = bool(cfg.get("rprime_col")) and "act_rp" in P and "act_rp" in A and "act_rp" in O
log0(f"  {cfg.get('rprime_col') or 'none found'}" + ("" if has_rp or not cfg.get("rprime_col") else
                                                        " (not available for all samples)"))

log0("\n0e. young-star flag in the candidate table")
log0(f"  columns: {young_cols or 'none'}; flagged stars: {len(young_ids)}")

log0(f"\nmain-sequence ridge (pool stars within {RIDGE_MAX_PC} pc, RUWE < 1.4; "
     f"{int((1000.0 / POOL_ALL.parallax < RIDGE_MAX_PC).sum())} stars): M_G at BP-RP 0.6 / 0.82 (Sun: 4.67) / 0.9 / 1.2 / 1.5 = " +
     " / ".join(f"{ridge(x):.2f}" for x in (0.6, 0.82, 0.9, 1.2, 1.5)))

# ---- samples (sizes only) ----
m2l = pd.to_numeric(O.get("m2_lower"), errors="coerce") * (factor or np.nan)
O["m2_lower_msun"] = m2l
p_low = pd.to_numeric(A.get("lowmass_candidate_hrd_proba"), errors="coerce")
p_exo = pd.to_numeric(A.get("exoplanet_candidate_hrd_proba"), errors="coerce")
SSUB = A[(p_low > P_LOW_MIN) & fgk(A) & (A.dmg >= v2.MS_CUT) & ~A.source_id.isin(young_ids)
         & A.act.notna()].copy()
SPL = SSUB[pd.to_numeric(SSUB.get("exoplanet_candidate_hrd_proba"), errors="coerce") > P_EXO_MIN]
SDARK = O[fgk(O) & (m2l >= DARK_M2[0]) & (m2l <= DARK_M2[1]) & (O.dmg >= v2.MS_CUT)
          & ~O.source_id.isin(SSUB.source_id) & O.act.notna()].copy()
SLUM = O[fgk(O) & O.act.notna()].copy()
fr = pd.to_numeric(SLUM.get("fluxratio"), errors="coerce") if "fluxratio" in SLUM else pd.Series(np.nan, SLUM.index)
f_src = "catalogue flux ratio" if fr.notna().mean() >= 0.5 else "overluminosity dM_G"
SLUM["f"] = fr if f_src.startswith("catalogue") else v2.flux_ratio_from_dmg(SLUM.dmg)
n_slum_all = len(SLUM)
SLUM = SLUM[np.isfinite(SLUM.f)].reset_index(drop=True)      # H7 uses only stars with an f (amendment 4)
log0("\nsamples (stars with an activity index, before matching)")
log0(f"  S-sub {len(SSUB)} (of which with significance {int(SSUB.orb_sig.notna().sum())}); "
     f"S-pl {len(SPL)}; S-dark {len(SDARK)}; S-lum {n_slum_all} (with an f for H7: {len(SLUM)})")
log0(f"  H7 light fraction f from: {f_src} (catalogue value present for {fr.notna().mean():.0%} of S-lum)")
log0(f"  look-alike pools: H8/H9 {len(P)} stars; H7 single main-sequence {len(P7)} stars")
if len(SDARK) < H8_MIN_DARK:
    log0(f"  NOTE: S-dark has fewer than {H8_MIN_DARK} stars; H8 will be reported as underpowered")
open(f"{OUT}/step0.log", "w").write("\n".join(lines0) + "\n")
json.dump(dict(m2_to_msun=factor, rho_m2up=rho_b, sig_source=sig_src, f_source=f_src, young_cols=young_cols,
               rprime=has_rp, n=dict(ssub=len(SSUB), spl=len(SPL), sdark=len(SDARK), slum=len(SLUM))),
          open(f"{OUT}/step0.json", "w"), indent=1, default=float)
if not args.run:
    emit(f"\nwrote {OUT}/step0.log - read it, then run with --run")
    sys.exit(0)
if not factor:
    sys.exit("m2 unit unknown: set M2_TO_MSUN in CONFIG")


# ============================== tests ========================================
rows = []


def pm(x):
    return f"{1000 * x:+.2f}" if np.isfinite(x) else "  nan"


def report(block, name, r, extra=""):
    emit(f"{name[:46]:46s} {pm(r['est'])} [{pm(r['lo'])},{pm(r['hi'])}] pm  p={r['p']:.4f}  "
         f"n={'/'.join(str(n) for n in r['ns'])}{extra}")
    rows.append(dict(block=block, name=name, est_nm=r["est"], lo_nm=r["lo"], hi_nm=r["hi"], p=r["p"],
                     n="/".join(str(n) for n in r["ns"])))


def cat(groups):
    gs = [g for g in groups if g is not None and g["n"]]
    if not gs:
        return None
    return dict(arr=np.concatenate([g["arr"] for g in gs]), hcl=np.concatenate([g["hcl"] for g in gs]),
                ccl=np.concatenate([g["ccl"] for g in gs]),
                rows=pd.concat([g["rows"] for g in gs], ignore_index=True),
                ctrl_ids=np.concatenate([g["ctrl_ids"] for g in gs]), n=sum(g["n"] for g in gs))


def mh_scales(base, c):
    return {**base, c: v2.MH_SCALE}


def with_mh(df, c):
    if c not in df:
        return df.iloc[:0]
    return df[np.isfinite(pd.to_numeric(df[c], errors="coerce"))].reset_index(drop=True)


# ---- H7 -----------------------------------------------------------------------
f_edges = v2.tertile_edges(SLUM.f)
SLUM["f_tert"] = v2.tertile_of(SLUM.f, f_edges)


def h7(hosts, pool, scales=v2.SCALES_H7, ycol="act", nb=NB, seed=7):
    g = v2.matched_group(hosts, pool, scales, ycol, K, extra=[c for c in scales if c not in v2.SCALES_H7])
    if g is None:
        return None, {k: np.nan for k in ("est", "lo", "hi", "p")} | dict(ns=[0, 0], se=np.nan, parts=[])
    t = g["rows"].f_tert.to_numpy()
    top, bot = v2.subgroup(g, t == 2), v2.subgroup(g, t == 0)
    return g, v2.combo([top, bot], [1, -1], nb, seed)


# ---- H8 -----------------------------------------------------------------------
sig_edges = v2.tertile_edges(SSUB.orb_sig)
lo_s, hi_s = np.nanmin(SSUB.orb_sig), np.nanmax(SSUB.orb_sig)


def h8_groups(ssub, sdark, pool, scales=hs.SCALES_BASE, ycol="act", extra=()):
    ssub = ssub[ssub.orb_sig.notna()]
    sdark = sdark[(sdark.orb_sig >= lo_s) & (sdark.orb_sig <= hi_s)]
    gs = v2.matched_group(ssub, pool, scales, ycol, K, extra)
    gd = v2.matched_group(sdark, pool, scales, ycol, K, extra)
    if gs is None or gd is None:
        return None
    return v2.strata_contrast(gs, gd, "orb_sig", sig_edges, STRATUM_MIN)   # merging rule of the plan


def h8_stat(G, nb=NB, seed=8):
    return v2.combo(G["subs"] + G["darks"], list(G["w"]) + list(-G["w"]), nb, seed)


# ---- H9 -----------------------------------------------------------------------
DARKH = pd.concat([SSUB.assign(_grp="sub"), SDARK.assign(_grp="dark")], ignore_index=True)
DARKH = DARKH[DARKH.orb_sig.notna()].reset_index(drop=True)
s9_edges = v2.tertile_edges(DARKH.orb_sig)
DARKH["s_tert"] = v2.tertile_of(DARKH.orb_sig, s9_edges)


def h9(hosts, pool, scales=hs.SCALES_BASE, ycol="act", nb=NB, seed=9, extra=()):
    g = v2.matched_group(hosts, pool, scales, ycol, K, extra)
    if g is None:
        return None, dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, se=np.nan, ns=[0, 0], parts=[])
    t = g["rows"].s_tert.to_numpy()
    return g, v2.combo([v2.subgroup(g, t == 0), v2.subgroup(g, t == 2)], [1, -1], nb, seed)


emit("\n== PRIMARY TESTS (differences in pm = 1e-3 nm; 95% sky-cluster bootstrap) ==")
g7, r7 = h7(SLUM, P7)
report("H7", "H7 D7 = top - bottom tertile of f", r7)
if g7 is not None:
    t7 = g7["rows"].f_tert.to_numpy()
    for k_, nm in ((0, "bottom"), (1, "middle"), (2, "top")):
        report("H7 parts", f"H7 Delta, {nm} f tertile", v2.combo([v2.subgroup(g7, t7 == k_)], [1], NB, 70 + k_))
    emit(f"   f tertile edges: {f_edges[0]:.3f}, {f_edges[1]:.3f} ({f_src})")
G8 = h8_groups(SSUB, SDARK, P)
if G8 is not None:
    r8 = h8_stat(G8)
    n_dark = G8["gd"]["n"]
    report("H8", "H8 D8 = Delta_w(S-sub) - Delta_w(S-dark)", r8,
           f"  strata {G8['strata']} w {np.round(G8['w'], 2).tolist()}")
    r8s = v2.combo(G8["subs"], list(G8["w"]), NB, 81)
    r8d = v2.combo(G8["darks"], list(G8["w"]), NB, 82)
    report("H8 parts", "H8 Delta_w(S-sub)", r8s)
    report("H8 parts", "H8 Delta_w(S-dark)", r8d)
else:
    r8 = dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, se=np.nan, ns=[0], parts=[])
    r8s = r8d = r8
    n_dark = 0
    emit("H8: S-sub or S-dark has too few matched hosts")
h8_underpowered = n_dark < H8_MIN_DARK
gsub_all = v2.matched_group(SSUB, P, hs.SCALES_BASE, "act", K)
rsub = v2.combo([gsub_all], [1], NB, 83)
report("H8 parts", "Delta(S-sub), all matched", rsub)
g9, r9 = h9(DARKH, P)
report("H9", "H9 D9 = low - high significance tertile", r9)

emit("\n== PLACEBOS (robust p<0.05 must occur in <= 10% of trials) ==")
rng = np.random.default_rng(2027)
pl = {}


def placebo_hosts(hosts, pool):
    """Amendment 9: at most PLACEBO_FRAC of the pool's size, drawn at random each trial,
    so that swapping look-alikes in as hosts does not empty the pool."""
    m = min(len(hosts), int(PLACEBO_FRAC * len(pool)))
    return hosts.iloc[np.sort(rng.choice(len(hosts), m, replace=False))]


emit(f"placebo hosts per trial: H7 {min(len(SLUM), int(PLACEBO_FRAC * len(P7)))} of {len(SLUM)}, "
     f"H9 {min(len(DARKH), int(PLACEBO_FRAC * len(P)))} of {len(DARKH)}")
d_, p_ = [], []
for t in range(args.placebo):
    fake, rest = v2.lookalike_swap(placebo_hosts(SLUM, P7), P7, v2.SCALES_H7, K, rng, ["f_tert"])
    _, r = h7(fake, rest, nb=NB_PL, seed=1000 + t)
    d_.append(r["est"]), p_.append(r["p"])
pl["H7"] = (np.nanmean(np.array(p_) < 0.05), np.nanmean(d_), np.nanstd(d_))
if G8 is not None:
    d_, p_ = [], []
    for t in range(args.placebo):
        subs, darks = [], []
        for s_ in G8["strata"]:
            a = v2.subgroup(G8["gs"], np.isin(G8["ts"], s_))
            b = v2.subgroup(G8["gd"], np.isin(G8["td"], s_))
            if a is None or b is None:
                subs.append(None), darks.append(None)
                continue
            both = cat([a, b])
            lab = rng.permutation(np.r_[np.ones(a["n"], bool), np.zeros(b["n"], bool)])
            subs.append(v2.subgroup(both, lab))
            darks.append(v2.subgroup(both, ~lab))
        r = v2.combo(subs + darks, list(G8["w"]) + list(-G8["w"]), NB_PL, 2000 + t)
        d_.append(r["est"]), p_.append(r["p"])
    pl["H8"] = (np.nanmean(np.array(p_) < 0.05), np.nanmean(d_), np.nanstd(d_))
d_, p_ = [], []
for t in range(args.placebo):
    fake, rest = v2.lookalike_swap(placebo_hosts(DARKH, P), P, hs.SCALES_BASE, K, rng, ["s_tert"])
    _, r = h9(fake, rest, nb=NB_PL, seed=3000 + t)
    d_.append(r["est"]), p_.append(r["p"])
pl["H9"] = (np.nanmean(np.array(p_) < 0.05), np.nanmean(d_), np.nanstd(d_))
for k_, (rate, md, sd) in pl.items():
    emit(f"{k_}: p<0.05 in {rate:.2f} of {args.placebo}; mean {pm(md)} pm (sd {1000 * sd:.2f})")
    rows.append(dict(block="placebo", name=k_, est_nm=md, lo_nm=np.nan, hi_nm=np.nan, p=rate, n=args.placebo))

emit("\n== [M/H] CHECK (GSP-Spec decides; GSP-Phot reported) ==")
mhr = {}
for c in MH:
    _, a7 = h7(with_mh(SLUM, c), with_mh(P7, c), mh_scales(v2.SCALES_H7, c), seed=71)
    report(f"[M/H] {c}", f"H7 + {c}", a7)
    G8m = h8_groups(with_mh(SSUB, c), with_mh(SDARK, c), with_mh(P, c), mh_scales(hs.SCALES_BASE, c), extra=(c,))
    a8 = h8_stat(G8m, seed=72) if G8m is not None else dict(est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, ns=[0])
    report(f"[M/H] {c}", f"H8 + {c}", a8)
    _, a9 = h9(with_mh(DARKH, c), with_mh(P, c), mh_scales(hs.SCALES_BASE, c), seed=73, extra=(c,))
    report(f"[M/H] {c}", f"H9 + {c}", a9)
    mhr[c] = dict(H7=a7, H8=a8, H9=a9)

# ---- decision rule (plan Sect. 6) ----
main = dict(H7=r7, H8=r8, H9=r9)
padj = dict(zip(main, v2.holm([main[k]["p"] for k in main])))


def excl0(r):
    return np.isfinite(r["lo"]) and (r["lo"] > 0 or r["hi"] < 0)


spec = mhr.get("mh_gspspec", {})
pos, why = {}, {}
for k_, r in main.items():
    c1 = excl0(r) and padj[k_] < 0.05
    c2 = k_ in pl and pl[k_][0] <= 0.10
    m = spec.get(k_)
    c3 = m is not None and excl0(m) and np.sign(m["est"]) == np.sign(r["est"])
    pos[k_] = bool(c1 and c2 and c3) and not (k_ == "H8" and h8_underpowered)
    why[k_] = (f"interval excludes 0 and Holm p<0.05: {'yes' if c1 else 'no'} (Holm p {padj[k_]:.4f}); "
               f"placebo <= 10%: {'yes' if c2 else 'no'}; [M/H] same sign, excludes 0: {'yes' if c3 else 'no'}"
               + ("; UNDERPOWERED (S-dark < 100 matched)" if k_ == "H8" and h8_underpowered else ""))

read = []
rows_by = {r["name"]: r for r in rows}
b7 = rows_by.get("H7 Delta, bottom f tertile", {})
bot_has0 = np.isfinite(b7.get("lo_nm", np.nan)) and b7["lo_nm"] <= 0 <= b7["hi_nm"]
if pos["H7"] and r7["est"] > 0 and bot_has0:
    read.append("R1: the v1 excess toward stellar companions is companion influence on the index, not activity (E1).")
elif pos["H7"]:
    read.append("R1: H7 is positive but not in the pattern the plan's outcome table names; see the numbers.")
else:
    read.append("R1: not explained by companion light at the strength H7 can detect (H7 not positive).")
if pos["H8"] and r8["est"] < 0 and r8s["est"] < 0:
    read.append("R2: substellar hosts are quieter than stars that passed the same astrometric detection: supports E3.")
elif not pos["H8"] and pos["H9"] and r9["est"] < 0:
    read.append("R2: the deficit follows detection difficulty: astrometric detection is not activity-blind (E2).")
elif not pos["H8"] and not pos["H9"] and np.isfinite(rsub["lo"]) and rsub["lo"] > R2_VALUE:
    read.append(f"R2: does not survive the clean definitions (Delta(S-sub) interval excludes {1000 * R2_VALUE:+.2f} pm).")
else:
    read.append("R2: inconclusive.")
v = ["# v2 verdict (written by 12_activity_v2.py straight after the primary tests)", "",
     "| Test | Estimate (pm) | 95% interval (pm) | raw p | Holm p | placebo rate | positive |",
     "|---|---|---|---|---|---|---|"]
for k_, r in main.items():
    v.append(f"| {k_} | {pm(r['est'])} | [{pm(r['lo'])}, {pm(r['hi'])}] | {r['p']:.4f} | {padj[k_]:.4f} | "
             f"{pl.get(k_, (np.nan,))[0]:.2f} | {'yes' if pos[k_] else 'no'} |")
v += ["", "Conditions:"] + [f"- {k_}: {why[k_]}" for k_ in main]
v += ["", f"Delta_w(S-sub) {pm(r8s['est'])} pm, Delta_w(S-dark) {pm(r8d['est'])} pm, "
          f"Delta(S-sub, all matched) {pm(rsub['est'])} [{pm(rsub['lo'])}, {pm(rsub['hi'])}] pm", "",
      "Reading (plan Sect. 6):"] + [f"- {x}" for x in read]
if h8_underpowered:
    v.append(f"- H8 had {n_dark} matched S-dark hosts (< {H8_MIN_DARK}): reported, not used for the verdict.")
if np.isfinite(r8.get("se", np.nan)):
    v.append(f"- H8 could see differences of about {1000 * 2.8 * r8['se']:.2f} pm with 80% power.")
open(f"{OUT}/verdict.md", "w").write("\n".join(v) + "\n")
emit("\n" + "\n".join(v))
pd.DataFrame(rows).to_csv(f"{OUT}/results_v2.csv", index=False)

# ============================== secondary ====================================
emit("\n== SECONDARY (reported, not used for the verdict) ==")
if has_rp:
    _, a = h7(SLUM[SLUM.act_rp.notna()], P7[P7.act_rp.notna()], ycol="act_rp", nb=NB_SEC)
    report("secondary R'", "H7 with R'_IRT", a)
    G = h8_groups(SSUB[SSUB.act_rp.notna()], SDARK[SDARK.act_rp.notna()], P[P.act_rp.notna()], ycol="act_rp")
    if G is not None:
        report("secondary R'", "H8 with R'_IRT", h8_stat(G, NB_SEC))
    _, a = h9(DARKH[DARKH.act_rp.notna()], P[P.act_rp.notna()], ycol="act_rp", nb=NB_SEC)
    report("secondary R'", "H9 with R'_IRT", a)
G = h8_groups(SPL, SDARK, P)
if G is not None:
    report("secondary S-pl", "H8 with S-pl", h8_stat(G, NB_SEC))
dpl = DARKH[~DARKH.source_id.isin(set(SSUB.source_id) - set(SPL.source_id))]
report("secondary S-pl", "H9 with S-pl", h9(dpl, P, nb=NB_SEC)[1])

tiers = load("rot_tiers.csv")
if tiers is not None and "tier" in tiers:
    gp = P.merge(tiers[["source_id", "tier"]], on="source_id")
    gp = gp[(gp.tier == "Gold") & fgk(gp) & gp.log_period.notna()]
    if len(gp) > 100:
        x, y = gp.log_period.to_numpy(float), gp.act.to_numpy(float)
        b = np.polyfit(x, y, 1)[0]
        bs = [np.polyfit(x[i], y[i], 1)[0] for i in np.random.default_rng(5).integers(0, len(x), (300, len(x)))]
        blo, bhi = np.percentile(bs, [2.5, 97.5])
        eq = rsub["est"] / b
        emit(f"index vs log10 P_rot (FGK pool, Gold periods, n={len(gp)}): slope {1000 * b:+.2f} pm/dex "
             f"[{1000 * blo:+.2f}, {1000 * bhi:+.2f}]")
        emit(f"equivalent d_logP of Delta(S-sub) = {eq:+.3f} dex (Kepler +0.056; v1 astrometric period "
             f"result +0.003 [-0.065, +0.072])")
        rows.append(dict(block="secondary equivalent d_logP", name="Delta(S-sub) / slope", est_nm=eq,
                         lo_nm=np.nan, hi_nm=np.nan, p=np.nan, n=len(gp)))

emit("\nrobustness of H8 / H9:")
variants = {
    "P_exo > 0.9": (SSUB[pd.to_numeric(SSUB.get("exoplanet_candidate_hrd_proba"), errors="coerce") > 0.9], SDARK),
    "astrometric-only solutions": (SSUB[~SSUB.soltype.astype(str).str.contains("SB1")],
                                   SDARK[~SDARK.soltype.astype(str).str.contains("SB1")]),
    "AstroSpectroSB1 only": (SSUB[SSUB.soltype.astype(str).str.contains("SB1")],
                             SDARK[SDARK.soltype.astype(str).str.contains("SB1")]),
    "G < 11": (SSUB[SSUB.g < 11], SDARK[SDARK.g < 11]),
    "G >= 11": (SSUB[SSUB.g >= 11], SDARK[SDARK.g >= 11]),
}
for cut in (-0.3, -0.75):
    a_ = A[(p_low > P_LOW_MIN) & fgk(A) & (A.dmg >= cut) & ~A.source_id.isin(young_ids) & A.act.notna()]
    d2 = O[fgk(O) & (m2l >= DARK_M2[0]) & (m2l <= DARK_M2[1]) & (O.dmg >= cut)
           & ~O.source_id.isin(a_.source_id) & O.act.notna()]
    variants[f"main-sequence cut {cut}"] = (a_, d2)
if "act_input" in P:
    for src in P.act_input.astype(str).value_counts().index[:2]:
        variants[f"input = {src}"] = (SSUB[SSUB.act_input.astype(str) == src], SDARK[SDARK.act_input.astype(str) == src])
for name, (a_, d_) in variants.items():
    pp = P if not name.startswith("input") else P[P.act_input.astype(str) == name.split("= ")[1]].reset_index(drop=True)
    G = h8_groups(a_, d_, pp)
    if G is not None:
        report("robustness H8", f"H8, {name}", h8_stat(G, NB_SEC))
    dh = pd.concat([a_.assign(_grp="sub"), d_.assign(_grp="dark")], ignore_index=True)
    dh = dh[dh.orb_sig.notna()].reset_index(drop=True)
    if len(dh) >= 30:
        dh["s_tert"] = v2.tertile_of(dh.orb_sig, s9_edges)
        report("robustness H9", f"H9, {name}", h9(dh, pp, nb=NB_SEC)[1])

if g7 is not None and "orb_period" in g7["rows"]:
    emit("\nH7 by orbital period at fixed f (short minus long):")
    per = pd.to_numeric(g7["rows"].orb_period, errors="coerce").to_numpy()
    for k_, nm in ((0, "bottom"), (1, "middle"), (2, "top")):
        a = v2.subgroup(g7, (t7 == k_) & (per < SHORT_P))
        b = v2.subgroup(g7, (t7 == k_) & (per >= SHORT_P))
        report("secondary H7 period", f"H7 {nm} f tertile: P<{SHORT_P:g} d minus P>={SHORT_P:g} d",
               v2.combo([a, b], [1, -1], NB_SEC, 90 + k_))

labels = load("labels_impostor.csv")        # exploratory (plan Sect. 9): source_id, label
if labels is not None and {"source_id", "label"} <= set(labels.columns):
    emit("\nexploratory impostor check:")
    lab = pd.concat([A, O], ignore_index=True).drop_duplicates("source_id").merge(labels, on="source_id")
    for name, grp in lab.groupby("label"):
        g = v2.matched_group(grp, P, hs.SCALES_BASE, "act", K)
        if g is not None:
            d = hs._stat(g["arr"], np.zeros(g["n"], int), "value")
            emit(f"  {name}: n={g['n']}, per-star offsets (pm): " + ", ".join(f"{1000 * x:+.1f}" for x in d))

pd.DataFrame(rows).to_csv(f"{OUT}/results_v2.csv", index=False)
emit(f"\nwrote {OUT}/verdict.md and {OUT}/results_v2.csv")
emit("DONE")
