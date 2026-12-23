# PLAN v2: what sets the activity of Gaia's astrometric hosts?

Companion light, astrometric detection selection, or the planet.

**Frozen 22 December 2026 (IST), before any v2 data were downloaded or any v2 test was run.**
The git commit that adds this file is the time stamp. Later changes go in the dated
"Amendments" section at the end, never into the text above it.

## 0. Relation to v1

- v1 (pipeline, logs, report) is frozen at tag `v1.0` (commit `afd1a59`). Its results are final.
  v2 does not re-run, re-tune or re-test any v1 test. In particular, the known-host activity
  deficit (v1 rule: "not confirmed", -0.48 [-0.96, +0.01] pm after GSP-Spec [M/H] matching) is
  **not** re-tested with new cuts. The v1 numbers are quoted only for context.
- This plan was written **after** seeing the v1 astrometric-host results (report Fig. 5), and
  its hypotheses come from them. The v1 numbers therefore do not count as evidence for v2.
- Several v2 host stars were already in v1, so v2 is not an independent sample. What is new:
  (i) comparison groups taken from Gaia's full astrometric-orbit table (stars whose companion
  is a star), (ii) a clean FGK, main-sequence host sample, (iii) companion and detection
  variables defined here, before looking.
- Anything not written here is post hoc and is labelled so in the v2 report.

## 1. The question

v1 left two results unexplained (activity index, host minus 10 look-alikes; 1 pm = 1e-3 nm;
star-to-star scatter about 9.5 pm):

- **R1.** Astrometric hosts as a group are *more* active, and the excess grows toward stellar
  companions: +1.15 pm at P_exo <= 0.5, +0.76 pm at 0.5-0.9, +0.39 pm at P_exo > 0.9; +2.0 and
  +1.6 pm in the two heavier tertiles of `m2_upper`.
- **R2.** The lightest tertile of `m2_upper` (< 0.398, catalogue units) is *less* active:
  -0.82 [-1.31, -0.34] pm, n = 823.

Three explanations:

- **E1, companion influence.** Light from an unresolved stellar companion (or two blended sets
  of lines, or stellar parameters biased by the blend) puts extra flux in the Ca II IRT line
  cores relative to the single-star template, so the index reads as "more active".
- **E2, astrometric detection selection.** Spots move the photocentre and add astrometric noise,
  so small orbits are found more easily around quiet stars. The method is then not
  activity-blind for the smallest companions.
- **E3, a real host property.** Stars with substellar companions are quieter than comparable
  stars (physics, or a population difference the matching misses).

## 2. Step 0: checks on catalogue columns (no host activity values used)

Run first, written to `results/v2/step0.log`, and read before any test. These checks may change
column names in the code. They may not change hypotheses, sample definitions (apart from
units), cuts or the decision rule.

- **0a. Units and meaning** of `m2_lower`, `m2_upper` (and `m1`, if present) in the DR4 mass
  table found by `04_fetch_astro_props.py`. Is there a flux-ratio column (in DR3
  `binary_masses`: `fluxratio`, `fluxratio_lower`, `fluxratio_upper`)? Record the answer.
- **0b. Does `m2_upper` track the primary?** Spearman correlation of `m2_upper` with `m1` (or
  with BP-RP if `m1` is absent) among astrometric hosts. If |rho| > 0.5, the v1 tertiles partly
  sorted stars by primary type; this is reported, and v2 uses q_up = m2_upper / m1 wherever
  a companion-mass bin is needed.
- **0c. Detection significance of the orbit.** Use the orbit table's own `significance`
  column (a0 / sigma_a0 in DR3) if present; otherwise a0 / sigma_a0 computed from the table.
  Decided now, in that order.
- **0d. Photosphere-corrected index.** Does DR4 publish R'_IRT (or another
  photosphere-corrected index) next to `activityindex`? If yes it is a secondary outcome.
- **0e. Young-star flag.** Does the DR4 exoplanet candidate table flag the young-host
  subsample? If yes, flagged stars are removed from the clean samples.

## 3. Samples

All samples keep the v1 quality cuts (G < 17.6, parallax/error > 10) and need an activity
index. RUWE is not cut for astrometric hosts (as in v1).

**Main-sequence ridge (new).** From the comparison pool with RUWE < 1.4: running median of M_G
in BP-RP bins of 0.05 mag. Overluminosity dM_G = M_G - ridge(BP-RP); negative means brighter
than a single main-sequence star of that colour. An equal-mass twin sits at about -0.75 mag.

**FGK cut (new).** 0.55 <= BP-RP <= 1.60 (about F5 to K5).

| Sample | Definition | Role |
|---|---|---|
| **S-sub** | DR4 astrometric hosts with `lowmass_candidate_hrd_proba` > 0.5 (dark companion < 80 M_J), FGK, dM_G >= -0.5, not young (0e) | substellar hosts, main sample |
| S-pl | S-sub with `exoplanet_candidate_hrd_proba` > 0.5 (< 20 M_J) | secondary |
| **S-dark** | any DR4 astrometric orbit (all solution types with an astrometric orbit) around an FGK primary, dark-companion mass `m2_lower` between 0.08 and 0.30 M_sun (after 0a), dM_G >= -0.5, not in S-sub | internal control: a companion that is a star but adds little light in the RVS band |
| **S-lum** | all DR4 astrometric orbits around FGK primaries, no dM_G cut | companion-light calibration (H7) |

Sizes are unknown until step 0. If S-dark has fewer than 100 matched hosts, H8 is reported
as underpowered and is not used for a verdict.

## 4. Matching

- **H8, H9:** v1 matching unchanged (G, BP-RP, M_G, sin(ecliptic latitude); K = 10; within-set
  adjustment; two-way sky-cluster bootstrap at HEALPix level 3), so v2 numbers compare
  directly with v1.
- **H7:** look-alikes are taken only from **single main-sequence stars** (pool stars with
  |dM_G| < 0.3 and RUWE < 1.4), matched on G, BP-RP, distance (1/parallax, +/-10%) and
  sin(ecliptic latitude), not on M_G. Reason: matching an overluminous binary on M_G picks
  look-alikes that are themselves overluminous (subgiants, metal-rich stars, other binaries),
  which hides the effect H7 measures.
- [M/H] (GSP-Spec, +/-0.15 dex) is added as a fifth matching variable in the [M/H] check
  required by the decision rule (Sect. 6).

## 5. Primary tests

**H7 (E1, companion influence).** In S-lum, split hosts into tertiles of the companion's
expected light fraction f. f is the catalogue flux ratio if 0a finds one; otherwise
f = 10^(-0.4 dM_G) - 1 from the overluminosity. Statistic:
D7 = Delta(top tertile of f) - Delta(bottom tertile of f).
E1 predicts D7 > 0, with Delta(bottom tertile) consistent with 0.

**H8 (E2 vs E3, the clean contrast).** Delta for S-sub and for S-dark, each against its own
look-alikes. Both groups passed the same astrometric pipeline. To compare them at equal
detection difficulty, both are split into tertiles of orbit significance (0c), with the edges
set on S-sub. S-dark stars outside S-sub's range are dropped. Each group's Delta is averaged
over strata with S-sub's stratum weights. If any stratum has fewer than 30 S-dark hosts,
adjacent strata are merged (lowest into middle first). Statistic:
D8 = Delta_w(S-sub) - Delta_w(S-dark).

**H9 (E2, detection selection).** In S-sub together with S-dark (dark companions only):
D9 = Delta(lowest significance tertile) - Delta(highest significance tertile), tertiles set
on the combined sample. E2 predicts D9 < 0: the quiet-host deficit is strongest where the
orbit is hardest to detect.

Uncertainties: two-way sky-cluster bootstrap (1,000 resamples), as in v1. Multiple testing:
Holm correction across H7, H8 and H9 at a family-wise 0.05. Raw and Holm-adjusted p are both
reported.

## 6. Decision rule (fixed now)

A primary test counts as **positive** only if all of the following hold:

1. its 95% interval excludes 0 and its Holm-adjusted p < 0.05;
2. its placebo rejects at p < 0.05 in at most 10% of 100 trials. H7 and H9: look-alikes pose as
   hosts, as in v1. H8: the S-sub / S-dark labels are shuffled within significance strata;
3. it keeps the same sign, with an interval excluding 0, when GSP-Spec [M/H] is added to the
   matching (GSP-Phot reported next to it).

| Outcome | Reading |
|---|---|
| H7 positive, Delta(bottom f tertile) ~ 0 | The v1 excess toward stellar companions (R1) is companion influence on the index, not activity. |
| H8 positive (D8 < 0) and Delta_w(S-sub) < 0 | Substellar hosts are quieter than stars that passed the same astrometric detection: supports E3. |
| H8 not positive, H9 positive (D9 < 0) | The deficit follows detection difficulty: astrometric detection is not activity-blind (E2). |
| H8 and H9 not positive, Delta(S-sub) interval excludes -0.82 pm | R2 does not survive clean definitions (a tertile effect, see 0b, or noise). |
| none of the above | Inconclusive; reported as such, with the size of effect each test could have seen. |

The verdict is written into `results/v2/verdict.md` straight after the single run, before
any secondary analysis.

## 7. Power (honest note)

v1 matched astrometric samples of about 800-1,400 hosts gave 95% half-widths of about 0.45-0.5
pm. After the FGK and main-sequence cuts, S-sub may hold 500-900 matched hosts (half-width
about 0.5-0.7 pm). D8 combines two such estimates, so its half-width is likely 0.7-1.0 pm, and
effects of about 1.0-1.4 pm are detectable with 80% power. R2 was -0.82 pm, so **H8 may be
underpowered for an effect of R2's size**. A null H8 is reported as "no difference larger
than X", with X from its interval, not as "no difference".

## 8. Secondary outcomes (reported, not used for the verdict)

- R'_IRT in place of `activityindex` for H7-H9, if 0d finds it.
- S-pl in place of S-sub.
- **Equivalent rotation offset.** Among FGK pool stars with a Gold DR4 period and an index,
  fit index vs log10 P_rot. Convert Delta(S-sub) into an equivalent d_logP and set it beside
  the Kepler value (+0.056 dex) and the v1 period result (+0.003 [-0.065, +0.072] dex).
- Robustness: P_exo > 0.9 only; astrometric-only solutions vs `AstroSpectroSB1`; G < 11 vs
  G >= 11; split by `activityindex_input`; main-sequence cut at -0.3 and -0.75 mag instead of
  -0.5.
- H7 split by orbital period (P < 10 d vs >= 10 d) at fixed f: tidal or magnetic interaction
  predicts the excess concentrates at short periods; companion light predicts no dependence.

## 9. Exploratory (outside the decision rule)

- **Impostor check.** Systems labelled in the literature as near-twin impostors or as
  confirmed substellar companions (Marcussen & Albrecht 2023, AJ 165, 266; Stefansson et al.
  2025; arXiv:2609.08590; the DR3 false positives listed in Sect. 6.2 of arXiv:2612.15775).
  Compare their activity offsets. If impostors sit clearly higher, the index is a possible
  impostor flag. That would be a **separate project and repository**, not part of v2.
- Not done here (noted for later): line width or index vs orbital phase in the DR4 epoch RVS
  spectra.

## 10. Out of scope

- Combining Gaia and TESS rotation periods (expected about 1.5-2x the v1 period sample, still
  short of a 3 sigma test of +0.056 dex; TESS periods are unreliable beyond about 10-15 d).
- Any new known-host (NASA) subgroup, and any rotation-period test.

## 11. Implementation

- `pipeline/11_fetch_v2.py`: finds the DR4 two-body orbit and mass tables through TAP_SCHEMA
  (as `04_fetch_astro_props.py` does) and downloads, for FGK primaries with an activity index,
  solution type, period, significance, mass bounds and any flux ratio. Uses
  `safeio.tap_async` (truncation-safe).
- `pipeline/12_activity_v2.py`: step 0 first (`results/v2/step0.log`), then a stop. After the
  log is read: H7-H9, placebos, [M/H] check, `verdict.md`, then the secondary outcomes.
- Before the real run, `test_synthetic.py` gains three checks: (a) a planted rise of the index
  with f is recovered by D7 and absent when not planted; (b) a planted significance-dependent
  deficit is recovered by D9; (c) on null data the stratified D8 rejects in at most 10% of
  25 trials.
- Outputs go to `results/v2/`. The v2 report keeps every v1 result unchanged.

## Amendments

All of the following were made on 22 December 2026, while writing and testing the code on
synthetic data, **before any v2 data were downloaded**. Hypotheses, samples, statistics and the
decision rule are unchanged unless stated.

1. **H7 matching drops G** (changes Sect. 4). Look-alikes for H7 are matched on BP-RP, distance
   (+/-10%) and sin(ecliptic latitude) only. Reason: matching G as well as distance fixes M_G to
   within about 0.46 mag, so binaries that are clearly overluminous find no single
   main-sequence look-alikes. In the synthetic check (`test_synthetic.py v2`, F) only about 40%
   of the top tertile of f was matched with G included, against about 93% without it. Those
   are exactly the stars H7 is about.
2. **Main-sequence ridge, implementation** (Sect. 3). Pool stars with M_G < 2.5 are left out
   first (no main-sequence star at BP-RP >= 0.55 is that bright), and in each 0.05-mag colour
   bin the median is recomputed three times from stars within +/-0.75 mag of the previous
   median, so giants and white dwarfs do not pull it.
3. **Look-alike pool.** As in v1, all known hosts and all candidate hosts are removed from the
   pool, and now also every star in the downloaded two-body orbit table (any solution type).
   H8 and H9 use v1's standard pool (control patches with an activity index), as v1's
   astrometric-host tests did, not the all-sky bright set.
4. **Source of f** (Sect. 5, H7). The catalogue flux ratio is used only if it is present for
   at least 50% of S-lum; otherwise f comes from dM_G for every star. One rule for all stars, so
   the two kinds of f are never mixed.
5. **One row per star.** Orbits: the most significant astrometric solution (types containing
   "Orbital" or "AstroSpectroSB1", as in v1). Masses: the row with the highest P_exo (as v1),
   then one with an m2_lower, preferring an astrometric ("Orbital") combination method.
6. **Bootstrap size in placebo trials:** a third of the main value (333 of 1,000) for speed. The
   primary tests use 1,000. On fake data with 100 trials each, the placebos rejected in 2%
   (H7), 7% (H8) and 5% (H9) of trials.
7. **Files.** Fetch: `pipeline/11_fetch_v2.py`. Analysis: `pipeline/12_activity_v2.py`, with
   shared code in `pipeline/v2_stats.py`. Outputs go to `v2_out/` in the working folder, and are
   copied to `results/v2/` for the repository. `pipeline/test_v2_dryrun.py` runs the whole
   analysis on fake input files.

The next two were made on 23 December 2026, **after step 0 and before any test**. Step 0 reads
catalogue columns only (no host activity values were used or looked at).

8. **Main-sequence ridge from pool stars within 200 pc** (changes the implementation in
   Sect. 3 and amendment 2). On the real pool, step 0 put the ridge at M_G 4.08 at the Sun's
   colour (BP-RP 0.82), 0.6 mag brighter than the Sun (4.67). Luminous, slightly evolved stars
   are overrepresented in a sample limited by apparent magnitude, and they pulled the median
   up. With that ridge an equal-mass twin (-0.75 mag) would pass the dM_G >= -0.5 cut, which
   defeats the cut's purpose. Built from the 34,569 pool stars within 200 pc, a sample limited
   more by volume than by brightness, the ridge gives 4.61 at the Sun's colour (100 pc: 4.76;
   300 pc: 4.51). The clipping of amendment 2 is kept.
9. **Placebo sample size.** In the real data the hosts outnumber the look-alike pools (about
   227,000 S-lum stars with a catalogue flux ratio; about 82,000 S-sub plus S-dark hosts
   against about 83,000 pool stars). Swapping one look-alike per host in as a fake host would
   remove most of the pool. So the H7 and H9 placebos draw, in each trial, a random subset of
   hosts of at most 10% of the pool's size, keeping their tertile labels. The H8 placebo (label
   shuffle within strata) is unchanged. The decision rule (at most 10% of 100 trials with
   p < 0.05) is unchanged.

Step 0 also reported, for the record: masses in M_sun, with `m2_lower` and `m2_upper` behaving
as bounds for a dark companion and for the largest flux ratio allowed (`fluxratio_lower` is 0
and `fluxratio_upper` mostly 1, although the archive describes them as 16th and 84th
percentiles); rho(m2_upper, m1) = +0.61 over 5,132 astrometric hosts, so the v1 tertiles of
`m2_upper` partly sorted stars by primary mass (0b); significance for 5,002 of 5,473 astrometric
candidate hosts; no young-star flag in the DR4 candidate table (0e); no photosphere-corrected
index (0d); and a catalogue flux ratio for 51% of S-lum, only from solutions that combine
astrometry with spectroscopy (`ASTROSPECTROSB1_M1`, `ORBITAL_SB1_M1`, `ORBITAL_LIA_M1`), so H7
uses those systems (amendment 4).
