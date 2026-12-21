# Quiet by selection or by physics? Planet-host stars in Gaia DR4 (v3.1)

## The question (reframed to be useful, not just "new data")
Earlier work asks "are planet hosts quieter / slower rotators than other stars?" and gets
conflicting answers (Kepler: hosts rotate slower, Binnenfeld+2026; hosts more modulated,
Araujo & Valio 2026; TESS: detection biased to quiet stars, Simpson+2023). The useful question is:

    HOW MUCH of the host/non-host difference is detection selection, and how much is physics
    (tidal spin-up, star-planet interaction, obliquity)?

Gaia DR4 lets you attack that because, unlike Kepler-only studies, it gives ONE homogeneous
photometric system for RV-, transit- and other-discovered hosts, F to M dwarfs, all sky,
with millions of matched controls.

## Three levers (what the code does)
1. PERIOD offset (primary):  log10 P_rot of host minus its matched controls.
2. AMPLITUDE offset at FIXED period: controls are matched on period as well, because amplitude
   falls steeply with period and hosts rotate slower (Masuda & Dong 2026 confounder lesson).
   `AMP|P` vs `CMD-only` in the output shows how large the confound would have been.
3. DETECTION fraction (secondary, caveated: depends on Gaia's unmodelled detection function).
Then split by discovery method (RV / transit), colour bin (~temperature; Masuda & Dong found the
sign changes with temperature), giant / hot Jupiter, and run the DOSE-RESPONSE regression:
does the host-control offset scale with planet mass (log_maxM) and orbital period (log_minP)?

## v3 PLAN - frozen 20 Dec 2026, BEFORE any real-data result was seen
(updated after the literature review in the project doc `host-vs-control-rotation-review.md`)

What changed from v2 and why:
- Rotation quality tiers (Distefano+2026): Gold = period recovered in >= 2 of the 140-d segments,
  Silver = 1, Bronze = full series only. The catalogue has no flag; 03_fetch_extras.py rebuilds it
  from the per-segment periods. Spurious scanning-law peaks (30.9, 41.5, 53.7 d) sit mostly in Bronze.
- Hot Jupiters are analysed SEPARATELY: tidal spin-up pushes the opposite way and would dilute
  a slow-rotation offset if pooled.
- Discovery-method split from ALL of a host's planets (NASA): transit / RV-without-transit /
  imaging / astrometry. Neither Kepler study reports this split.
- NEW key sample: hosts of Gaia DR4 astrometric planet candidates. Astrometry is not hampered by
  spots or line broadening, and these planets (1-3 au) are too far out for tides. RUWE cut is waived
  for these hosts only (the planet's own wobble raises RUWE); a RUWE<1.4 version is reported too.
- Bright control supplement (G<11, ~10% of the sky) so bright RV / astrometric hosts get look-alikes.

PRIMARY test (one number, decided now):
  PERIOD offset d_logP = <log10 P_rot(host) - log10 P_rot(matched controls)>,
  Gold+Silver periods with alias periods removed, all hosts EXCEPT hot Jupiters.
  Prediction from Kepler (Binnenfeld+2026, ~13.7% at P<20 d): d_logP ~ +0.06 dex.

Pre-registered hypotheses and how to read them:
| id | test (PRIMARY variant)                     | reading                                                    |
|----|--------------------------------------------|------------------------------------------------------------|
| H1 | non-HJ hosts, d_logP                       | > 0 confirms Kepler with Gaia; ~0 (CI excludes +0.06) = no offset in Gaia |
| H2 | DR4 astrometric-candidate hosts, d_logP    | > 0 as large as H1 => not (only) activity-driven selection; ~0 while H1 > 0 => selection |
| H3 | hot-Jupiter hosts, d_logP                  | < 0 (tidal spin-up, Tejada Arevalo+2021)                   |
| H4 | RV-without-transit vs any-transit, d_logP  | selection predicts different sizes (RV most activity-sensitive) |
| H5 | AMP|P in colour bins                       | cool hosts +0.07-0.09 dex, hot ~0 (Masuda & Dong 2026 after their correction) |
Robustness (reported, not used to choose the headline): all tiers; Gold only; P <= 20 d;
astrometric hosts with RUWE<1.4; planet-mass companions only; colour bins; dose-response on
log(min orbital period) and log(max planet mass).
Validity gate: placebo rejection rate must be <= ~10% in every test before H1-H5 are read.
Honest power note: the astrometric sample may give only tens of hosts with Gold/Silver periods;
then H2 can only say "consistent with / excludes ~+0.06 dex" and must be written that way.
Hot Jupiters are both easy to detect and strongly interacting; the gradients in small/wide
planets and the astrometric sample are what separate selection from physics.
Deferred to a second paper: scoring stars as likely hidden hosts (only worth it if H2 > 0).

## Amendments - 20 Dec 2026, ~23:30 IST (method fixes, hypotheses unchanged)
Made after a first run whose host numbers were seen, but which FAILED the validity gate
(placebo detection test rejected in 21% of trials) and turned out to use only 518 hosts
with real periods. H1-H5, the primary test and the variants are unchanged. These fixes
answer the placebo failure and were chosen without regard to which way host results pointed:
1. Inference: a two-way sky-cluster bootstrap (HEALPix level-3 regions; hosts and controls
   resampled separately) gives the primary p-value and 95% interval. On synthetic NULL data
   with scanning-law-like sky-correlated detection and clumped hosts (like the Kepler field),
   permutation p-values gave 27-33% false positives, the bootstrap 0-7% (30 realizations;
   test_synthetic.py scenario E). Permutation p is still printed, in brackets.
2. Bias-corrected matching: within-set linear adjustment (Abadie & Imbens 2011) with slopes
   estimated from controls only; unadjusted estimates are printed too.
3. G tolerance doubled (0.5 mag) below G = 11, where controls are scarce and Gaia photometry
   is at its precision floor (only 28 of 511 RV hosts were matched before).
4. DR4 rows with best_rotation_period = 0 are activity-cycle / RV-only entries, NOT rotation
   detections: only 518 hosts (not 2,188) have real periods. A diagnostic compares how often
   hosts and matched controls have such rows.
5. Astrometric samples from the candidate table: astrometric-orbit solutions (solution_type
   'Orbital*' or 'AstroSpectroSB1'). H2 = those with exoplanet_candidate_hrd_proba > 0.5 (the
   catalogue's high-confidence definition, from 04_fetch_astro_props.py); also reported:
   exoplanet-selected (origin 'ExoProba'), the same with RUWE < 1.4, and the rest (likely brown
   dwarfs / low-mass stars) as a contrast sample.
6. Extra strata: Kepler field vs the rest of the sky.
7. (21 Dec, ~10:55, before any tiered result) Tiers now follow the AUTHORS' OWN reconstruction
   (github.com/elisadistefa/A-galactic-census-of-stellar-magnetic-activity,
   scripts/classify_quality_samples.py): from best_rotation_period, num_valid_segments and the
   full-series period pts (last element of segments_rotation_period):
   Bronze = num_valid_segments == 1 and best == pts; Gold = num_valid_segments > 2, or == 2 with
   |best - pts|/best > 0.2; Silver = the rest. Two earlier home-made rebuilds were discarded
   after comparing them with raw archive rows.

8. (21 Dec, ~15:00, POST HOC - after seeing diag3.py) Detection-matched design added as a
   clearly labelled post-hoc analysis: each host WITH a period is compared with its 10 nearest
   look-alikes that ALSO have a period (same matching variables, within-set adjustment,
   sky-cluster bootstrap, placebo). Reason: in the pre-registered design most matched sets hold
   only ~1 detected control, which made the period test noisy and unstable (e.g. the hot-Jupiter
   +0.43 dex shrank to +0.05 when matched among detected stars). The pre-registered results are
   reported unchanged; the post-hoc ones are reported as such. On null synthetic bright hosts the
   new test averages +0.002 dex and rejects in 4% of 25 trials (calibrated).

9. (21 Dec, ~15:10, EXPLORATORY) Chromospheric activity added: Gaia DR4 Ca II IRT activity
   index (05_fetch_activity.py, 06_activity.py). Measured for nearly every bright star (G < ~13),
   so it avoids the rotation-detection selection and covers the bright RV and astrometric hosts.
   Same matching, adjustment, sky-cluster bootstrap and placebo. Reported as exploratory.

10. (21 Dec, ~15:20, EXPLORATORY) Sky-matched controls for the Kepler field
   (07_fetch_kepler_controls.py, 08_kepler_sky.py). Reason: the NASA-host amplitude excess came
   only from Kepler-field hosts and reversed sign elsewhere, and no all-sky control patch lies in
   that field. Compares Kepler hosts with (A) all-sky and (B) Kepler-field controls, plus (C) a
   sky null: ordinary Kepler-field look-alikes vs all-sky controls. Bootstrap sky clusters at
   HEALPix level 5 inside the field. Verified on synthetic data with a pure sky systematic:
   A shows it, B removes it, C reproduces it.

11. (21 Dec, ~16:45) Activity download made truncation-safe: the archive can cut a result short
   at its row limit (pyvo reports status "overflow"); safeio.tap_async now treats that as an
   error, so the range is split until complete. Activity ranges re-downloaded into act_parts3/
   with 4 queries at a time. (No scientific change.)
   The tier step had 14 truncated ranges (extras4.log) - the cause of the 6,917 rotation entries
   without a tier. Tiers re-downloaded into rot_parts4/ with the same protection and 4 queries
   at a time; the Gold/Silver variants of 02_analyze.py are re-run on the complete tiers.

12. (21 Dec 2026, exploratory) Robustness checks of the activity result (H6, 06_activity.py),
   decided after seeing it, so they are reported as post-hoc checks, not as a test:
   09_fetch_robust.py downloads DR4 [M/H] (every GSP-Spec / GSP-Phot [M/H] column it finds in
   TAP_SCHEMA) for all stars of the activity comparison, and an all-sky set of bright stars
   (G < 9.5, RUWE < 1.4, parallax S/N > 10) with an activity index, so bright RV hosts get
   look-alikes. 10_activity_robust.py then reruns the comparison
   (1) with [M/H] added to the matching (+/-0.15 dex), next to the same stars without it;
   (2) by the source of the input stellar parameters (activityindex_input);
   (3) for astrometric hosts by P_exo bin and by tertile of the companion-mass upper limit,
       and for NASA hosts and controls with RUWE < 1.2;
   (4) for RV hosts with the all-sky bright controls added (with and without [M/H]).
   Placebos (50 trials) for the [M/H]-matched primary and astrometric tests and for the
   bright-pool RV test. Output: activity_robust.log, activity_robust_results.csv.

## Verified vs not
- Verified (synthetic data): injected period shift and amplitude-at-fixed-period shift recovered;
  null not flagged; placebo ~5%; period-confound case gives ~0 with period matching but a false
  offset with colour/magnitude-only matching; dose-response slope recovered, null covariate ~0.
- NOT verified: `00_inspect_schema.py` and `01_fetch.py` have never touched the real archives.
  DR4 column names (rotation period/amplitude, `ruwe`, per-segment periods, candidate table) and NASA `gaia_dr3_id` are
  guesses; Step 0 tells you which are wrong.

## Known limitations (state them in the paper)
- Detection of rotation in Gaia favours short periods and depends on G and scanning pattern;
  matching on G, colour, abs. magnitude and ecliptic latitude reduces but cannot remove this.
- Unmatched confounders: age, metallicity (planet occurrence rises with metallicity), unresolved
  binaries below the RUWE cut, undetected planets in controls (conservative).
- NASA `pl_bmasse` mixes measured and radius-inferred masses; check `pl_bmassprov`.
- Planet detection preferring quiet stars cannot be undone by matching; the method split and
  dose-response are the tools for it.

## Getting to a paper
1. Freeze the analysis plan above (date it), run the real data once, report ALL strata.
2. Quick route: a short research note (e.g. RNAAS) or arXiv preprint; fuller route: A&A Letter /
   MNRAS if the dose-response is informative. Paper-worthiness depends on the result.
3. Involve your advisor now. Scoop risk is real (the Mazeh and Gaia DPAC groups are close to this).
   A collaboration or a quick preprint is safer than a long solo race.

## Running on a remote machine over a flaky link (lessons from the first run)
- Gaia archive may answer HTTP 503 (overloaded, e.g. after a release): scripts now retry with growing waits.
- Run the download in the background so a dropped SSH session cannot kill it:
      nohup python3 01_fetch.py > fetch.log 2>&1 &
      tail -n 5 fetch.log        # Ctrl+C leaves tail, not the job
  If hosts.csv exists already: `nohup python3 01_fetch.py --resume > fetch.log 2>&1 &`
- Same for the analysis: `nohup python3 02_analyze.py > analyze.log 2>&1 &` then `sed -n '1,40p' analyze.log`.
- VPN with a small MTU (1200) froze the terminal on big outputs; lower the MTU of the VPN adapter,
  or print/view small pieces only.
