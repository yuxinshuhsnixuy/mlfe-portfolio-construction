> **Scope.** This is the original course handoff. The archive names and bundled CSV files mentioned below refer to the private submission. For the public repository, start with the [synthetic example](../README.md#run-the-synthetic-example).

# MLFE Final Project

- `README.md` gives the setup and reproduction steps.
- `Final_Project_Report.pdf` presents the methods, results and limitations.
- `Final_Project_Slides.pptx` is the presentation deck.
- `Final_Project_Slides.pdf` is a fixed-layout copy for viewing or printing.
- `Final_Project_Code.zip` contains the code, tests, dependency lock, summary data and detailed README.
- `Final_Project_Reproduction_Notes.md` is the mount erratum in Appendix C. It lists two additional manifests for Engineered 8 only.
- `Report_Figures.py` draws the report's four PDF figures.

## Checks without licensed data

Extract `Final_Project_Code.zip` first. Follow its README to set up 64-bit Python 3.12.8. Activate the virtual environment and run these commands from the extracted code root with fresh output paths.

```shell
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s pre_oos_audit/tests -v
python -B -m portfolio_fe demo --models M1 M2 M3 M5 --out reproduction/synthetic
python -B submission_reporting/rebuild_report.py --aggregate-only --out reproduction/report-aggregate
```

The first two commands run the unit tests. The demo uses synthetic data. The last command rebuilds 13 standard tables and three PNG figures from the included summaries.

## Table 2 with licensed WRDS data

With the original WRDS extracts, follow Route B in the code README through `prepare`. Then run the following command to reproduce Table 2.

```shell
python -B -m portfolio_fe tune --prepared reproduction/prepared --models M1 M2 M3 M4 M5 M6 --out reproduction/tuned
```

In `reproduction/tuned/validation_scores.csv`, the six `selected=True` rows give the chosen hyperparameters and mean monthly Rank IC (`mean_rank_ic`) over 47 validation months.

## Out-of-sample results and report figures

Formal out-of-sample (OOS) fitting, prediction, scoring and replay require approval records and restricted evidence omitted from this package. "01 authorization" is our team's internal approval step, and "06 review" is our independent review of the proposed run. We rebuilt OOS tables and figures from archived results without rerunning those stages from raw data.

For the four report figures, place `Report_Figures.py` in the full project's `report/` folder and run `python -B Report_Figures.py` there. It writes to `fig/` and requires the project's `../results/` directory, which is not bundled here. The PCA figure requires diagnostics and loadings from the archived M3 fit.
