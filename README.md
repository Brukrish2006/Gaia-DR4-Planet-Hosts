# Planet hosts vs look-alike field stars in Gaia DR4

Do stars with planets rotate, spot or flare differently from similar stars without known planets? And if they do, is that physics, or just a side effect of planets being easier to find around quiet stars?

This repository holds the code, run logs, figures and report of a student project that tested this with *Gaia* Data Release 4 (December 2026). Each planet host is compared with ten look-alike field stars. Gaia's own astrometric planet hosts serve as a sample whose detection does not depend on stellar activity.

**Report:** [`report/hostvar_report.pdf`](report/hostvar_report.pdf) (10 pages, with methods, figures, tables and references).

## Results in brief

- **Rotation and spots: no robust difference.** Gaia's astrometric hosts ($P_{\rm exo}>0.5$) rotate like their look-alikes: $+0.003$ [$-0.065$, $+0.072$] dex. This rules out period offsets above about 18% but does not rule out the Kepler-based 14%.
- **The spot-amplitude excess of Kepler-field hosts is a sky-position effect in DR4.** Ordinary Kepler-field stars show the same $+0.17$ dex excess against all-sky look-alikes, and the host excess vanishes against Kepler-field look-alikes.
- **Known hosts are slightly less chromospherically active** than look-alikes ($-0.62$ pm in the Ca II IRT activity index, against a star-to-star scatter of about 9.5 pm). The effect is strongest for radial-velocity hosts ($-2.6$ pm) and absent in the Kepler field, which fits detection selection. After matching on metallicity it becomes borderline ($-0.48$ [$-0.96$, $+0.01$] pm, $p = 0.057$).
- **Gaia's astrometric hosts are not less active as a group**, but those with the lightest companions are.
- A decision rule written before the final checks classifies the activity result as **not confirmed**, so the project is closed here.

![Activity index, host minus look-alikes](report/figs/fig4_activity.png)

## Repository layout

| Folder | Contents |
| --- | --- |
| `pipeline/` | Download and analysis scripts (Python), numbered in the order they were written |
| `results/` | Run logs and result tables from the final runs |
| `report/` | Report (PDF and LaTeX source), `make_figures.py`, figures as vector PDFs |
| `docs/PIPELINE_NOTES.md` | Pipeline notes: frozen analysis plan, dated amendments 1–12, known limitations |

Raw downloads (about 2 million comparison stars) are not included. The scripts rebuild them from the public archives.

## Reproducing

Requirements: Python 3.10 or newer (the runs used 3.14), and

```
pip install -r requirements.txt
```

Run from inside `pipeline/`. Downloads take hours, so start them in the background, for example `nohup python3 -u 01_fetch.py > fetch.log 2>&1 &`.

| Step | Script | Output |
| --- | --- | --- |
| 0 | `00_inspect_schema.py` | Checks DR4 table and column names |
| 1 | `01_fetch.py` | `hosts.csv`, `controls.csv` (known hosts; 200 random sky patches) |
| 2 | `03_fetch_extras.py` | Discovery methods, astrometric hosts, bright controls, rotation tiers |
| 3 | `04_fetch_astro_props.py` | Planet probability and companion-mass bounds |
| 4 | `02_analyze.py` | Rotation and amplitude analysis, placebo |
| 5 | `05_fetch_activity.py`, `06_activity.py` | Activity index and comparison |
| 6 | `07_fetch_kepler_controls.py`, `08_kepler_sky.py` | Kepler-field sky test |
| 7 | `09_fetch_robust.py`, `10_activity_robust.py` | Activity robustness checks |
| – | `diag.py`, `diag3.py` | Diagnostics |
| – | `test_synthetic.py` | Validation on synthetic data |

Then `python3 report/make_figures.py` redraws the figures from `results/`.

Practical notes for the Gaia archive: anonymous queries stop after 60 s, so the scripts query by `source_id` ranges and split slow ranges. The archive can also return a truncated result with only a warning; `safeio.tap_async` treats that as an error and splits the query.

## v2 extension

v1 is frozen at tag `v1.0`. The v2 run is done: its verdict, numbers and logs are in [`results/v2/`](results/v2/), and a draft paper covering v1 and v2 is in [`paper/`](paper/) (`hostvar_paper.tex`, compiled to `hostvar_paper.pdf`; not yet submitted or reviewed). The paper is also available as a preprint on Zenodo: [doi:10.5281/zenodo.25553709](https://doi.org/10.5281/zenodo.25553709). The follow-up asks what sets the activity of Gaia's astrometric hosts: companion light, astrometric detection selection, or the planet. Its plan, frozen before any v2 data, is [`docs/PLAN_v2.md`](docs/PLAN_v2.md).

| Step | Command | Output |
| --- | --- | --- |
| check | `python3 test_synthetic.py v2` and `python3 test_v2_dryrun.py` | synthetic checks F-H; full run on fake files |
| fetch | `nohup python3 -u 11_fetch_v2.py > fetch_v2.log 2>&1 &` | `v2_*.csv`, `v2_fetch_config.json` |
| step 0 | `python3 12_activity_v2.py` | `v2_out/step0.log` (read it, then go on) |
| run | `nohup python3 -u 12_activity_v2.py --run > activity_v2.log 2>&1 &` | `v2_out/verdict.md`, `v2_out/results_v2.csv` |

Run from `pipeline/`, in the folder that holds the v1 data files.

## Methods in one paragraph

Each host gets the 10 nearest comparison stars inside a box in apparent magnitude, colour, absolute magnitude and ecliptic latitude (optionally [M/H]). Small leftover mismatches are removed with a within-set linear adjustment fitted on the comparison stars only. Uncertainties come from a two-way bootstrap over HEALPix sky regions, because nearby stars share Gaia's measurement quirks. Every test has a placebo in which look-alike stars pose as hosts; 12 of 13 placebos rejected at most 10% of the time.

## Status and caveats

This is an unreviewed student project. Several analyses (the detection-matched rotation design, the Kepler sky test, the activity comparison and its robustness checks) were added after earlier results were seen; they are labelled post hoc or exploratory in the report and in `docs/PIPELINE_NOTES.md`. No formal multiple-testing correction was applied.

## Citation

If you use this code, please cite the repository (see `CITATION.cff`).

## Acknowledgements

This work has made use of data from the European Space Agency (ESA) mission *Gaia* (https://www.cosmos.esa.int/gaia), processed by the *Gaia* Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the *Gaia* Multilateral Agreement. This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program. Analysis code was written with the assistance of an AI model (Claude, Anthropic).

## License

MIT, see `LICENSE`.
