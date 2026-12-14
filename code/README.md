# Machine Learning for Portfolio Construction and Trading

NYU Machine Learning in Financial Engineering · Project 2 · Team 2-T1 · Rui Geng and Xinshu Yu

Run the commands from this `code/` directory. The public edition includes the research code and synthetic tests. The aggregate tables, CSV dependency inventory and frozen archives referenced by the course package are excluded. Route A uses generated data. Routes B and C require separate inputs, described in [Frozen dependencies](submission_tools/Frozen_Dependencies.md).

## Environment

The reference interpreter is **64-bit CPython 3.12.8**. The version lock includes the dependencies for CSV/GZIP processing, model fitting and plotting. Use a fresh virtual environment with `PYTHONPATH` and `PYTHONHOME` unset. The commands below are for PowerShell. On Unix, use the virtual environment interpreter at `.venv/bin/python`. LightGBM on macOS may require the system OpenMP runtime. The submission validation was run on Windows.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --only-binary=:all: --no-deps -r requirements-reproduction.lock
& $py -m pip check
& $py -B submission_tools/check_environment.py
```

When public package downloads are unavailable, supply vetted wheels for the locked versions and platform:

```powershell
& $py -m pip install --no-index --find-links "D:\authorized-wheelhouse" --only-binary=:all: --no-deps -r requirements-reproduction.lock
```

## A. Synthetic end to end

This route creates synthetic input, computes Raw 13 and labels, selects model parameters, fits fixed models, forecasts and replays portfolios. M1/M2/M3/M5 exercise Ridge, LightGBM, training-only PCA and Random Forest.

```powershell
& $py -B -m unittest discover -s tests -v
& $py -B -m unittest discover -s pre_oos_audit/tests -v
& $py -B -m portfolio_fe demo --models M1 M2 M3 M5 --out reproduction/synthetic
```

Each output path must be new. Use the per-stage manifests for input and artifact hashes.

## B. Authorized inputs to model panels

Rui coordinates the project archives. Xinshu coordinates the historical raw version and PCA handoff. Use your institution's credentials for upstream data. Ask the data custodian to confirm access and mount the exact historical version read-only if the report needs byte-for-byte verification. Current downloads can have different historical revisions and formats. Use the dependency manifest to compare them.

```powershell
$rawArchive = "D:\licensed\xinshu-original-handoff"
$raw = Join-Path $rawArchive "WRDS数据_2004-2025"
$frozen = "D:\licensed\team2t1-frozen-project"
& $py -B submission_tools/frozen_dependencies.py verify --raw-root $rawArchive --scope raw-source
& $py -B -m submission_repro.raw.run_handoff --raw-root $raw --out reproduction/handoff --rebuild-upstream
& $py -B -m submission_repro.raw.run_handoff --raw-root $raw --out reproduction/handoff --verify
& $py -B -m portfolio_fe prepare --data-dir reproduction/handoff/data --out reproduction/prepared
& $py -B -m submission_repro.raw.verify_raw_rebuild --rebuilt reproduction/handoff --frozen-original $rawArchive --frozen-handoff "$frozen/handoff_xinshu/data" --prepared reproduction/prepared --frozen-prepared "$frozen/results/real_data_prepared_v04_r1" --out reproduction/raw-comparison.json
```

The handoff command builds the month-end panel, two CSV audits and four standardized tables in that order. It accepts `--audit-root` and `--panel` for explicit upstream locations. The preparation step builds the Raw 13 panel, eligibility, contemporaneous and forward-return label timing and the execution calendar. The historical month-end source return is an audit field. The formal return uses executable entry and exit dates.

For Engineered 8, follow [Engineered input regeneration](submission_tools/Engineered_Inputs.md). Regenerated files have their own provenance. The formal entry points check the original frozen bytes, including source and manifest versions.

The input contract and conventions are described in [Team_2-T1_Data_Handoff.md](Team_2-T1_Data_Handoff.md), [OOS_Preregistration_v1.md](OOS_Preregistration_v1.md) and [OOS_Engineered_Buffer_Snapshot_Addendum.md](OOS_Engineered_Buffer_Snapshot_Addendum.md).

## C. Frozen results to report tables and figures

For the aggregate route, restore the original summary CSVs and manifest locally under `submission_reporting/aggregate_inputs/` first. The licensed route recomputes from the sealed predictions and ledgers, using the dependency manifest to mount the project-relative paths. Use a new output directory outside the frozen mount.

```powershell
& $py -B submission_reporting/rebuild_report.py --aggregate-only --out reproduction/report-aggregate
& $py -B submission_tools/frozen_dependencies.py verify --project-root . --source-root $frozen --scope report
& $py -B submission_reporting/rebuild_report.py --frozen-root $frozen --out reproduction/report-from-seals
```

The report covers core M1–M6, Engineered 8 versus Raw 13, Buffer 50/80 and 50/60, and monthly EW. The comparison windows follow each continuously verifiable ledger, including the core M6 prefix and E2's 22-month prefix. Daily executable EW and the separate classroom monthly EW answer different questions. The S&P 500 TR self-comparison IR and the RF self-comparison Sharpe are undefined. Core Rank IC uses the preregistered fields. Archived CSVs remain the source for historical artifact verification.

## Formal entry points

Use `--help` to inspect the commands, or run the stated read-only checks in an authorized, project-shaped mount with the pinned inputs. Fitting, scoring, prediction and portfolio replay require an action-specific 01 authorization and 06 review tied to the input files, source and output path. The existing authorizations certify their historical code and release directories. A run from the revised code requires a new review and approval. The ZIP includes no active authorization records.

| Stage | Module for `python -B -m …` | Action or read-only entry |
|---|---|---|
| Core fixed fit / predict | `pre_oos_audit.fixed_batch` | `fit_fixed` / `predict_fixed`, scope `core_only` |
| Core Rank IC | `pre_oos_audit.score_fixed` | `--help` for approved-job arguments |
| Core equal-weight replay | `pre_oos_audit.replay` | `--help`; `pre_oos_audit.replay_preflight` audits the calendar and inputs |
| E fixed fit | `results.oos_engineered_fixed_fit_candidate_v04.fit_fixed` | `audit-inputs`; approved action `fit-fixed` |
| E fixed prediction | `results.oos_engineered_fixed_predict_candidate_v04.predict_fixed` | `audit-inputs`; approved action `predict-fixed` |
| E Rank IC | `results.oos_engineered_rank_ic_candidate_v04.rank_ic` | `audit-inputs`; approved action `evaluate-forecasts` |
| E strict Top 50 | `results.oos_engineered_top50_replay_candidate_v04.replay` | `audit-inputs`; approved action `replay-equal` |
| E Buffer | `results.oos_engineered_buffer_replay_candidate_v04.replay` | `audit-inputs`; approved action `replay-buffer` |
| Monthly EW | `results.ew_monthly_repair_v04.build_ew_monthly_benchmark` | `--out NEW_DIRECTORY`, read-only use of mounted inputs |

For the original private code ZIP only, run `python -B submission_tools/build_code_zip.py verify PATH_TO_ZIP`. The in-archive `Package_Contents.json` registers all payload files. The separate validation log records which licensed checks ran and which formal actions remain contingent on approval.
