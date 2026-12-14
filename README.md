# Machine Learning for Portfolio Construction and Trading

**[Rui Geng](https://github.com/RyeGeng)** · **[Xinshu Yu](https://github.com/yuxinshuhsnixuy)**  
Equal contributors · New York University · Machine Learning in Financial Engineering · Team 2-T1

[Read the report](report/Final_Project_Report.pdf) · [View the slides](slides/Final_Project_Slides.pdf) · [Download the PowerPoint](slides/Final_Project_Slides.pptx) · [Reproduction guide](code/README.md)

Can a more accurate stock ranking produce a better portfolio after trading costs? We study historical S&P 500 constituents, compare ridge regression with LightGBM and random forests, and test how principal component analysis changes the results. The core portfolios target the 50 highest-scoring securities each month at equal weights. Our main trading-cost assumption is five basis points per side.

The held-out period covers signals from January 2020 through October 2025. Individual strategies have different spans of verified returns. The [paper](report/Final_Project_Report.pdf) compares strategies over their common verified dates and reports trading costs, turnover and risk-adjusted performance.

## Repository guide

| Location | Contents |
|---|---|
| [code/portfolio_fe](code/portfolio_fe/) | Feature engineering, model selection, portfolio construction and replay |
| [code/configs](code/configs/) · [code/tests](code/tests/) | Experiment configuration and unit tests |
| [code/pre_oos_audit](code/pre_oos_audit/) · [code/results](code/results/) | Pre-test checks, archived execution specifications and research modules |
| [code/submission_reporting](code/submission_reporting/) | Scripts for rebuilding the research tables and figures |
| [code/submission_repro](code/submission_repro/) · [code/submission_tools](code/submission_tools/) | Source reconstruction, dependency inventory and verification |
| [report](report/) · [slides](slides/) | Final paper, figure script and presentation |
| [docs](docs/) | Original submission guide and the [Engineered 8 reproduction note](docs/Final_Project_Reproduction_Notes.md) |

## Run the synthetic example

Use 64-bit CPython 3.12.8. Run these commands from the repository root in a POSIX shell. The [code guide](code/README.md) includes instructions for PowerShell, the synthetic experiment and both test suites.

```sh
cd code
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --no-deps -r requirements-reproduction.lock
python -m pip check
python -B submission_tools/check_environment.py
python -B -m portfolio_fe demo --models M1 M2 M3 M5 --out reproduction/synthetic
```

The demo generates synthetic observations locally and exercises feature construction, model selection, prediction and portfolio replay. Choose a new output directory for each run. From the same environment, run the test suites with:

```sh
python -B -m unittest discover -s tests -v
python -B -m unittest discover -s pre_oos_audit/tests -v
```

## Data and reproducibility

This public release contains source code, documentation, the paper and the presentation. It excludes the raw and processed datasets, aggregate CSVs, archived model outputs, private ledgers, dependency inventory and submission archives. The paper and slides contain the authors' published tables and charts.

The [project guide](code/README.md) documents the research workflow. The aggregate-report command and the [paper figure script](report/Report_Figures.py) require separate local files. The [data access guide](code/submission_tools/Frozen_Dependencies.md) describes the source data and historical versions needed for verification.

## Authorship

Rui Geng and Xinshu Yu contributed equally to this project. Names appear in alphabetical order by family name. Citation metadata is available in [CITATION.cff](CITATION.cff).
