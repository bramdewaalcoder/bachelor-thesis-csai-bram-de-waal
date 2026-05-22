# Quantifying Interpersonal Coordination in Musical Ensembles Through Multivariate Time-Series Modeling

Bachelor thesis code repository. Cognitive Science & Artificial Intelligence, Tilburg University.

**Author:** Bram de Waal
**Supervisor:** dr. Travis Wiltshire
**Second reader:** Malou van der Velde, MSc.

---

## What this project does

Investigates whether musicians in chamber-music ensembles coordinate their timing, using the URMP dataset (recordings of 44 classical pieces, 2-5 performers each, recorded individually following a shared conducting video).

Three research questions:

1. **RQ1.** Do multivariate VAR models predict performer inter-onset intervals (IOIs) better than univariate AR models?
2. **RQ2.** Does any VAR advantage exceed what's seen in surrogate ensembles (performers from different pieces paired together)?
3. **Additional analysis.** Are there directional Granger-causal relationships between performers?

Main findings:
- VAR does not consistently beat AR (56% win rate, mean ΔR² = −0.30).
- The VAR advantage in real ensembles is statistically indistinguishable from surrogates (*t*(837) = −1.52, *p* = .130), which points to shared score structure rather than genuine coordination.
- However, 17.4% of directional performer pairs show significant Granger causality (3.5× chance level), present in 69% of pieces. Suggests coordination exists locally and per-pair, just not as a global VAR-detectable property.

---

## Setup

**Python 3.11.5** is required. To set up a clean environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs the pinned versions of all dependencies (numpy 2.4.3, pandas 3.0.1, statsmodels 0.14.6, scipy 1.17.1, matplotlib 3.10.8).

**Dataset.** The URMP dataset (~12 GB) is not included in the repo. Download from the [URMP Dryad page](https://datadryad.org/stash/dataset/doi:10.5061/dryad.ng3r2xh) and place the `Dataset/` folder at:

```
data/raw/Dataset/
```

Each piece should be a subdirectory containing `Notes_*.txt` files (note-level annotations).

---

## Running the analyses

The notebooks are numbered to be run in order:

| Notebook | Purpose | Approx. runtime |
|---|---|---|
| `01_preprocessing.ipynb` | Loads IOIs, outlier handling, sanity checks | 30 s |
| `02_eda.ipynb` | Sequence length variability, normalization, autocorrelation | 1 min |
| `03_ar_model.ipynb` | Fits AR models per performer, AIC lag selection | ~5 min |
| `04_var_model.ipynb` | Fits VAR models per piece, computes AR vs VAR ΔR² | ~5 min |
| `05_surrogate_analysis.ipynb` | Builds 700 surrogate ensembles, compares to real, robustness check | **15-25 min** |
| `06_granger_causality.ipynb` | Pairwise directional Granger tests across all pieces | ~5 min |
| `07_figures.ipynb` | Runs the figure scripts in `src/figures/` to regenerate thesis figures | ~10 s |

Notebooks 03-06 each write their results to `data/results/*.csv`, which the figure scripts then consume.

---

## Repo structure

```
.
├── README.md
├── requirements.txt              pinned dependencies
├── notebooks/                    analysis pipeline (run in order)
│   ├── 01_preprocessing.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_ar_model.ipynb
│   ├── 04_var_model.ipynb
│   ├── 05_surrogate_analysis.ipynb
│   ├── 06_granger_causality.ipynb
│   └── 07_figures.ipynb
├── src/
│   ├── preprocessing.py          IOI extraction, outlier handling, tempo + length normalization
│   ├── models.py                 AR / VAR fitting, surrogate construction, Granger test
│   ├── evaluation.py             RMSE, R², ΔR², Cohen's d, real-vs-surrogate t-test
│   └── figures/                  thesis figure generation scripts
│       ├── palette.py            shared colors and font sizes (toggle: thesis white / poster dark)
│       ├── fig_ar_vs_var.py
│       ├── fig_real_vs_surrogate.py
│       └── fig_granger.py
├── data/
│   ├── raw/Dataset/              URMP dataset, not in repo, download separately
│   └── results/                  CSV outputs from notebooks 03-06
├── figures/                      generated PNG figures
├── DECISIONS.md                  log of methodological decisions
└── RESULTS_SUMMARY.md            quick numerical reference
```

---

## Methodological notes

A few choices the code makes that are worth knowing about up front:

- **IOIs are extracted from onset times only** (column 0 of `Notes_*.txt`). Pitch and duration are ignored.
- **Outlier replacement** is one-sided: IOIs above `mean + 3*SD` get replaced with the performer's mean. Large IOIs are rests between phrases, not anomalies.
- **Two normalization steps** before modeling:
  1. *Tempo*: divide each performer's IOIs by their own mean, removing absolute tempo differences.
  2. *Length*: resample to equal length via linear interpolation (`numpy.interp`), needed because VAR requires equal-length series.
- **AIC** is used to select lag order (1 to 20), with the cap reduced to `n_train // 5` for AR and `n_train // (5*k)` for VAR (where *k* is the ensemble size) to avoid overfitting short sequences.
- **80/20 train/test split** holds out the last 20% for out-of-sample evaluation.
- **Surrogate construction** pairs performers from different pieces of the same ensemble size (50 surrogates per size group, seed 42). Real timing structure preserved, real-time coordination removed.
- **Granger causality** uses statsmodels' `VAR.test_causality()` with an F-test, α = .05, all pairs tested directionally.

More detail in the thesis Methods section.
