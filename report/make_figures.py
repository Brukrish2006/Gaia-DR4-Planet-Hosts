"""Figures for the hostvar report. Every number is read from the pipeline's own output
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

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
os.chdir(RES)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, GREY, DARK = "#0072B2", "#D55E00", "#8c8c8c", "#333333"
W = 6.3   # text width in inches


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight")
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
fig, axs = plt.subplots(1, 2, figsize=(W, 3.1), sharey=True, gridspec_kw=dict(wspace=0.08))
y = np.arange(len(rows))[::-1]
for ax, (k, lo, hi, lab) in zip(axs, [("dP", "dPlo", "dPhi", r"$\Delta\log_{10}P_{\rm rot}$ (dex)"),
                                      ("dA", "dAlo", "dAhi", r"$\Delta\log_{10}A$ (dex)")]):
    ax.axvline(0, color=DARK, lw=0.6)
    if k == "dP":
        ax.axvline(KEPLER_LIT, color=GREY, lw=0.8, ls="--")
        ax.text(KEPLER_LIT - 0.012, -0.85, "Kepler-based value (+0.056 dex)", fontsize=7, color=GREY, va="center", ha="right")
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
fig, axs = plt.subplots(1, 2, figsize=(W, 1.75), sharey=True, gridspec_kw=dict(wspace=0.08))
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
fig, ax = plt.subplots(figsize=(W, 3.3))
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
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7.5, frameon=False)
save(fig, "fig4_activity")

# ---------------------------------------------------------------- Figure 4: astrometric gradient
pbins = [("$P_{\\rm exo}\\leq0.5$", "astrometric, P_exo<=0.5"), ("$0.5<P_{\\rm exo}\\leq0.9$", "astrometric, 0.5<P_exo<=0.9"),
         ("$P_{\\rm exo}>0.9$", "astrometric, P_exo>0.9")]
m2 = act[(act.block == "baseline") & act["sample"].str.contains("m2_upper")].reset_index(drop=True)
mlabels = []
for s in m2["sample"]:
    t = s.replace("astrometric, m2_upper ", "")
    mlabels.append(("lightest third\n($m_{2}^{\\rm up}<$" + t[2:] + ")") if t.startswith("<") else
                   ("heaviest third\n($m_{2}^{\\rm up}\\geq$" + t[3:] + ")") if t.startswith(">=") else
                   "middle third\n(" + t.replace("-", "–") + ")")
fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, items, title in [
        (axs[0], [(l, arow("baseline", s)) for l, s in pbins], "(a) by planet probability"),
        (axs[1], [(l, dict(d=r.d * 1e3, lo=r.lo * 1e3, hi=r.hi * 1e3, n=int(r.n)))
                  for l, (_, r) in zip(mlabels, m2.iterrows())], "(b) by companion-mass upper limit (tertiles)")]:
    x = np.arange(len(items))
    ax.axhline(0, color=DARK, lw=0.6)
    for xi, (l, r) in zip(x, items):
        ax.plot([xi, xi], [r["lo"], r["hi"]], color=ORANGE, lw=1.4)
        ax.plot(xi, r["d"], "o", color=ORANGE, ms=4.5)
        ax.text(xi + 0.08, r["d"], f"$n$={r['n']}", fontsize=7, color=GREY, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in items], fontsize=8)
    ax.set_xlim(-0.5, len(items) - 0.3)
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(axis="x", length=0)
    if ax is axs[1]:
        ax.tick_params(axis="y", length=0)
axs[0].set_ylabel(r"$\Delta$ activity index (pm)")
axs[1].spines["left"].set_visible(False)
save(fig, "fig5_astrometric_gradient")

# ---------------------------------------------------------------- Figure 5: placebo calibration
a4, ka, al, ar = (open(f).read() for f in ("analyze4.log", "kepler_sky.log", "activity.log", "activity_robust.log"))
pl = []
m = re.search(r"primary sample:\nrobust p<0.05: det ([\d.]+), period ([\d.]+), amp ([\d.]+)", a4)
pl += [("Rotation: detection, known-host-like", float(m.group(1))),
       ("Rotation: period, known-host-like", float(m.group(2)))]
m = re.search(r"primary sample:.*?post-hoc det-matched: robust p<0.05 period ([\d.]+), amp ([\d.]+)", a4, re.S)
pl += [("Rotation (det.-matched): period, known-host-like", float(m.group(1))),
       ("Rotation (det.-matched): amplitude, known-host-like", float(m.group(2)))]
m = re.search(r"astrometric look-alikes:\nrobust p<0.05: det ([\d.]+), period ([\d.]+), amp ([\d.]+)", a4)
pl += [("Rotation: detection, astrometric-like", float(m.group(1))),
       ("Rotation: period, astrometric-like", float(m.group(2)))]
m = re.search(r"det-matched: robust p<0.05 period ([\d.]+), amp ([\d.]+).*?\n\s+detection: robust p<0.05 ([\d.]+)", ka)
pl += [("Kepler-field controls: period", float(m.group(1))), ("Kepler-field controls: amplitude", float(m.group(2)))]
m = re.search(r"primary sample: robust p<0.05 in ([\d.]+)", al)
pl += [("Activity: known-host-like", float(m.group(1)))]
m = re.search(r"astrometric look-alikes: robust p<0.05 in ([\d.]+)", al)
pl += [("Activity: astrometric-like", float(m.group(1)))]
for lab, pat in [("Activity + [M/H]: known-host-like", r"NASA, no hot Jupiter \[\+mh_gspspec\]: robust p<0.05 in ([\d.]+)"),
                 ("Activity + [M/H]: astrometric-like", r"astrometric, P_exo>0.5 \[\+mh_gspspec\]: robust p<0.05 in ([\d.]+)"),
                 ("Activity, bright pool: RV-host-like", r"any RV planet \[\+bright pool\]: robust p<0.05 in ([\d.]+)")]:
    pl.append((lab, float(re.search(pat, ar).group(1))))
fig, ax = plt.subplots(figsize=(W, 3.0))
y = np.arange(len(pl))[::-1]
ax.barh(y, [v for _, v in pl], color=[ORANGE if v > 0.10 else GREY for _, v in pl], height=0.6)
ax.axvline(0.05, color=DARK, lw=0.6, ls=":")
ax.axvline(0.10, color=DARK, lw=0.8, ls="--")
ax.text(0.052, len(pl) - 0.3, "nominal 5%", fontsize=7, color=DARK)
ax.text(0.102, len(pl) - 0.3, "10% limit", fontsize=7, color=DARK)
ax.set_yticks(y)
ax.set_yticklabels([l for l, _ in pl], fontsize=8)
for yi, (_, v) in zip(y, pl):
    ax.text(v + 0.002, yi, f"{v:.2f}", fontsize=7, va="center", color=DARK)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("fraction of placebo trials with sky-cluster $p<0.05$")
ax.set_xlim(0, 0.16)
save(fig, "fig1_placebo")

pd.DataFrame(pl, columns=["placebo", "rate"]).to_csv(os.path.join(RES, "placebo_rates.csv"), index=False)
print("rotation:", {k: (v["dP"], v["dA"], v["n"]) for k, v in rot.items()})
print("sky null:", skynull)
print("placebos:", pl)
