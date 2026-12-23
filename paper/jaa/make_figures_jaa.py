"""JAA-format figures (Helvetica-type font, all text >= 8 pt at final size, 17.5 cm page width).
Based on report/make_figures.py. Figures for the hostvar report. Every number is read from the pipeline's own output
files (analyze4.log, kepler_sky.log/kepler_sky_results.csv, activity_robust_results.csv,
activity.log, activity_robust.log); nothing is typed in by hand except labels.
Reads ../results/, writes vector PDFs to figs/."""
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(RES)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Nimbus Sans", "Liberation Sans", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.03,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.wspace": 0.04,
})
BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#8c8c8c", "#333333"
W = 6.85  # JAA text width is 17.5 cm = 6.89 in; figures are included at natural size


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.eps"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- parse the logs
def posthoc(log, variant, sample):
    """detection-matched line from analyze4.log's POST-HOC summary"""
    txt = open(log).read().split("POST-HOC, detection-matched design")[1]
    for line in txt.splitlines():
        if line.startswith(variant) and f"| {sample}" in line:
            m = re.search(r"d_logP ([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\] \| d_amp ([+-][\d.]+) "
                          r"\[([+-][\d.]+),([+-][\d.]+)\] n=(\d+)", line)
            v = list(map(float, m.groups()))
            return dict(dP=v[0], dPlo=v[1], dPhi=v[2], dA=v[3], dAlo=v[4], dAhi=v[5], n=int(v[6]))
    raise KeyError(sample)


A4 = "analyze4.log"
rot = {
    "NASA, no hot Jupiter": posthoc(A4, "baseline: all tiers", "PRIMARY: no hot Jupiter"),
    "NASA, hot Jupiter": posthoc(A4, "baseline: all tiers", "hot Jupiter"),
    "NASA, outside Kepler": posthoc(A4, "baseline: all tiers", "no HJ, outside Kepler field"),
    "Gaia, P_exo>0.5": posthoc(A4, "baseline: all tiers", "DR4 astrometric, P_exo>0.5"),
    "Gaia, exo-selected": posthoc(A4, "baseline: all tiers", "DR4 astrometric, exoplanet-selecte"),
    "Gaia, other": posthoc(A4, "baseline: all tiers", "DR4 astrometric, other (BD/low-mas"),
}
ks = pd.read_csv("kepler_sky_results.csv")
for comp, key in (("A vs all-sky controls", "Kepler A"), ("B vs Kepler-field controls", "Kepler B")):
    r = ks[(ks["sample"] == "Kepler-box hosts, no hot Jupiter") & (ks.comparison == comp)].iloc[0]
    rot[key] = dict(dP=r.d_logP_dm, dPlo=r.d_logP_dm_lo_rob, dPhi=r.d_logP_dm_hi_rob, dA=r.d_amp_dm,
                    dAlo=r.d_amp_dm_lo_rob, dAhi=r.d_amp_dm_hi_rob, n=int(r.n_detmatch))
m = re.search(r"d_logP mean ([+-][\d.]+) \(sd ([\d.]+)\), d_amp mean ([+-][\d.]+) \(sd ([\d.]+)\)",
              open("kepler_sky.log").read())
skynull = dict(dP=float(m.group(1)), sP=float(m.group(2)), dA=float(m.group(3)), sA=float(m.group(4)))
# Kepler-based literature value: host period ratio 13.7% higher (Binnenfeld et al. 2026a)
KEPLER_LIT = np.log10(1.137)

act = pd.read_csv("activity_robust_results.csv")


def arow(block, sample):
    r = act[(act.block == block) & (act["sample"] == sample)].iloc[0]
    return dict(d=r.d * 1e3, lo=r.lo * 1e3, hi=r.hi * 1e3, n=int(r.n), p=r.p)   # nm -> pm


# ---------------------------------------------------------------- Figure 1: rotation and amplitude
rows = [("Known hosts, no hot Jupiters", "NASA, no hot Jupiter", BLUE),
        ("Known hosts, hot Jupiters", "NASA, hot Jupiter", BLUE),
        ("Known hosts outside Kepler field", "NASA, outside Kepler", BLUE),
        ("Kepler-field hosts vs all-sky controls", "Kepler A", BLUE),
        ("Kepler-field hosts vs Kepler-field controls", "Kepler B", BLUE),
        ("Gaia astrometric, $P_{\\rm exo}>0.5$", "Gaia, P_exo>0.5", ORANGE),
        ("Gaia astrometric, exoplanet-selected", "Gaia, exo-selected", ORANGE),
        ("Gaia astrometric, BD/low-mass", "Gaia, other", ORANGE)]
fig, axs = plt.subplots(1, 2, figsize=(W, 3.5), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, (k, lo, hi, lab) in zip(axs, [("dP", "dPlo", "dPhi", r"$\Delta\log_{10}P_{\rm rot}$ (dex)"),
                                      ("dA", "dAlo", "dAhi", r"$\Delta\log_{10}A$ (dex)")]):
    ax.axvline(0, color=DARK, lw=0.6)
    if k == "dP":
        ax.axvline(KEPLER_LIT, color=GREY, lw=0.8, ls="--")
        ax.text(KEPLER_LIT - 0.012, -0.85, "Kepler-based value (+0.056 dex)", fontsize=8, color=GREY, va="center", ha="right")
    for yi, (label, key, c) in zip(y, rows):
        r = rot[key]
        ax.plot([r[lo], r[hi]], [yi, yi], color=c, lw=1.4, solid_capstyle="butt")
        ax.plot(r[k], yi, "o", color=c, ms=4.5)
    ax.set_xlabel(lab)
    ax.set_xlim(-0.33, 0.33)
    ax.set_ylim(-1.2, len(rows) - 0.5)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(y)
axs[0].set_yticklabels([f"{l} ($n$={rot[k]['n']})" for l, k, _ in rows])
axs[0].set_title("(a) rotation period", fontsize=9, loc="left")
axs[1].set_title("(b) spot-modulation amplitude", fontsize=9, loc="left")
axs[1].spines["left"].set_visible(False)
save(fig, "fig2_rotation_amplitude")

# ---------------------------------------------------------------- Figure 2: Kepler sky test
fig, axs = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
labels = ["A: Kepler hosts vs all-sky controls", "B: Kepler hosts vs Kepler-field controls",
          "C: ordinary Kepler-field stars vs all-sky controls"]
y = np.array([2, 1, 0])
for ax, (k, lo, hi, s, lab) in zip(axs, [("dP", "dPlo", "dPhi", "sP", r"$\Delta\log_{10}P_{\rm rot}$ (dex)"),
                                         ("dA", "dAlo", "dAhi", "sA", r"$\Delta\log_{10}A$ (dex)")]):
    ax.axvline(0, color=DARK, lw=0.6)
    for yi, key in zip(y[:2], ["Kepler A", "Kepler B"]):
        r = rot[key]
        ax.plot([r[lo], r[hi]], [yi, yi], color=BLUE, lw=1.4)
        ax.plot(r[k], yi, "o", color=BLUE, ms=4.5)
    ax.plot([skynull[k] - skynull[s], skynull[k] + skynull[s]], [0, 0], color=GREY, lw=1.4)
    ax.plot(skynull[k], 0, "D", color=GREY, ms=4.5)
    ax.set_xlabel(lab)
    ax.set_xlim(-0.2, 0.33)
    ax.set_ylim(-0.5, 2.5)
    ax.tick_params(axis="y", length=0)
axs[0].set_yticks(y)
axs[0].set_yticklabels(labels)
axs[0].set_title("(a) rotation period", fontsize=9, loc="left")
axs[1].set_title("(b) spot-modulation amplitude", fontsize=9, loc="left")
axs[1].spines["left"].set_visible(False)
save(fig, "fig3_kepler_sky_test")

# ---------------------------------------------------------------- Figure 3: activity
MH = "mh_gspspec"
arows = [
    ("Known hosts, no hot Jupiters", arow("baseline", "NASA, no hot Jupiter"),
     arow(f"metallicity {MH}", f"NASA, no hot Jupiter [+{MH} matched]"), BLUE),
    ("Known hosts outside Kepler field", arow("baseline", "NASA, no HJ, outside Kepler"),
     arow(f"metallicity {MH}", f"NASA, no HJ, outside Kepler [+{MH} matched]"), BLUE),
    ("Known hosts in Kepler field", arow("baseline", "NASA, no HJ, Kepler field"), None, BLUE),
    ("Known hosts, hot Jupiters", arow("baseline", "NASA, hot Jupiter"),
     arow(f"metallicity {MH}", f"NASA, hot Jupiter [+{MH} matched]"), BLUE),
    ("Known hosts with an RV planet*", arow("bright pool", "NASA, any RV planet (no HJ) [+bright pool]"),
     arow("bright pool + metallicity", f"NASA, any RV planet (no HJ) [+bright, +{MH}]"), BLUE),
    ("Gaia astrometric, $P_{\\rm exo}>0.5$", arow("baseline", "astrometric, P_exo>0.5"),
     arow(f"metallicity {MH}", f"astrometric, P_exo>0.5 [+{MH} matched]"), ORANGE),
    ("Gaia astrometric, exoplanet-selected", arow("baseline", "astrometric, exoplanet-selected"),
     arow(f"metallicity {MH}", f"astrometric, exoplanet-selected [+{MH} matched]"), ORANGE),
    ("Gaia astrometric, BD/low-mass", arow("baseline", "astrometric, other (BD/low-mass)"),
     arow(f"metallicity {MH}", f"astrometric, other (BD/low-mass) [+{MH} matched]"), ORANGE),
]
fig, ax = plt.subplots(figsize=(W, 3.7))
y = np.arange(len(arows))[::-1] * 1.0
ax.axvline(0, color=DARK, lw=0.6)
for yi, (label, b, mm, c) in zip(y, arows):
    ax.plot([b["lo"], b["hi"]], [yi + 0.17, yi + 0.17], color=c, lw=1.2)
    ax.plot(b["d"], yi + 0.17, "o", mfc="white", mec=c, mew=1.1, ms=4.5)
    if mm is not None:
        ax.plot([mm["lo"], mm["hi"]], [yi - 0.17, yi - 0.17], color=c, lw=1.2)
        ax.plot(mm["d"], yi - 0.17, "o", color=c, ms=4.5)
ax.set_yticks(y)
ax.set_yticklabels([f"{l} ($n$={b['n']}/{mm['n'] if mm else '–'})" for l, b, mm, _ in arows])
ax.tick_params(axis="y", length=0)
ax.set_xlabel(r"$\Delta$ activity index, host $-$ look-alikes (pm)   [negative = calmer than look-alikes]")
ax.plot([], [], "o", mfc="white", mec=DARK, label="matched on $G$, colour, $M_G$, ecliptic latitude")
ax.plot([], [], "o", color=DARK, label="also matched on [M/H] (GSP-Spec)")
ax.legend(loc="lower center", bbox_to_anchor=(0.3, 1.0), ncol=2, fontsize=8, frameon=False)
save(fig, "fig4_activity")


# ---------------------------------------------------------------- Figure 5: stage-2 tests (H7, H8, H9)
v2 = pd.read_csv("v2/results_v2.csv")


def vrow(block, name):
    r = v2[(v2.block == block) & (v2.name == name)].iloc[0]
    return dict(d=r.est_nm * 1e3, lo=r.lo_nm * 1e3, hi=r.hi_nm * 1e3)


def nsum(s):
    return sum(int(t) for t in str(s).split("/"))


fig, axs = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw=dict(width_ratios=[3, 2.1, 3]))
ax = axs[0]
parts = [("faintest\ncompanions", vrow("H7 parts", "H7 Delta, bottom f tertile"), "44,595"),
         ("middle", vrow("H7 parts", "H7 Delta, middle f tertile"), "45,052"),
         ("brightest\ncompanions", vrow("H7 parts", "H7 Delta, top f tertile"), "36,804")]
ax.axhline(0, color=DARK, lw=0.6)
for i, (l, r, n) in enumerate(parts):
    ax.plot([i, i], [r["lo"], r["hi"]], color=BLUE, lw=1.4)
    ax.plot(i, r["d"], "o", color=BLUE, ms=4.5)
ax.set_xticks(range(3))
ax.set_xticklabels([l for l, _, _ in parts])
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel(r"$\Delta$ activity index (pm)")
ax.set_title("(a) H7: third of flux ratio", loc="left")
ax.tick_params(axis="x", length=0)
ax = axs[1]
h8 = [("substellar\nhosts", vrow("H8 parts", "H8 Delta_w(S-sub)"), ORANGE),
      ("faint stellar\ncompanions", vrow("H8 parts", "H8 Delta_w(S-dark)"), BLUE)]
ax.axhline(0, color=DARK, lw=0.6)
for i, (l, r, c) in enumerate(h8):
    ax.plot([i, i], [r["lo"], r["hi"]], color=c, lw=1.4)
    ax.plot(i, r["d"], "o", color=c, ms=4.5)
ax.set_xticks(range(2))
ax.set_xticklabels([l for l, _, _ in h8])
ax.set_xlim(-0.5, 1.5)
ax.set_ylim(axs[0].get_ylim())
ax.set_title("(b) H8", loc="left")
ax.tick_params(axis="x", length=0)
ax = axs[2]
c3 = [("$D_7$", vrow("H7", "H7 D7 = top - bottom tertile of f"), vrow("[M/H] mh_gspspec", "H7 + mh_gspspec")),
      ("$D_8$", vrow("H8", "H8 D8 = Delta_w(S-sub) - Delta_w(S-dark)"), vrow("[M/H] mh_gspspec", "H8 + mh_gspspec")),
      ("$D_9$", vrow("H9", "H9 D9 = low - high significance tertile"), vrow("[M/H] mh_gspspec", "H9 + mh_gspspec"))]
ax.axhline(0, color=DARK, lw=0.6)
for i, (l, b, m) in enumerate(c3):
    ax.plot([i - 0.12, i - 0.12], [b["lo"], b["hi"]], color=DARK, lw=1.3)
    ax.plot(i - 0.12, b["d"], "o", color=DARK, ms=4.5)
    ax.plot([i + 0.12, i + 0.12], [m["lo"], m["hi"]], color=DARK, lw=1.3)
    ax.plot(i + 0.12, m["d"], "o", mfc="white", mec=DARK, mew=1.1, ms=4.5)
ax.plot([], [], "o", color=DARK, label="baseline matching")
ax.plot([], [], "o", mfc="white", mec=DARK, label="+ [M/H] (GSP-Spec)")
ax.legend(loc="upper right", frameon=False, handletextpad=0.2, borderaxespad=0.0)
ax.set_xticks(range(3))
ax.set_xticklabels([l for l, _, _ in c3])
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-0.9, 2.6)
ax.set_title("(c) the three contrasts", loc="left")
ax.tick_params(axis="x", length=0)
save(fig, "fig5_v2_tests")
