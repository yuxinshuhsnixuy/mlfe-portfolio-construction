# Engineered 8 inputs

Mount the frozen r1 panel and schedule, market handoff, feature-screening and formula archives, and E validation tuning records at the project-relative paths listed under the Engineered scopes in `Frozen_Dependencies.csv` (private inventory). The feature generator uses those relative names. Create the output directory tree outside the historical preparation directory.

```powershell
$py = ".\.venv\Scripts\python.exe"
$engineered = "reproduction/engineered-inputs"
& $py -B -m results.oos_engineered_buffer_input_v04.prepare_engineered_inputs --out $engineered
& $py -B -m results.oos_engineered_buffer_input_v04.build_supervised_inputs --frozen-root . --features-dir "$engineered/features" --out "$engineered/raw_crosscheck"
& $py -B -m results.oos_engineered_buffer_input_v04.input_preparation_manifest build --prepared-root $engineered --frozen-root .
& $py -B -m results.oos_engineered_buffer_input_v04.input_preparation_manifest verify --prepared-root $engineered --frozen-root .
```

For the supervised and top-manifest steps, `--frozen-root` can point directly at a separate authorized project-shaped mount. Keep `--features-dir` set to the output of the feature generator. The supervised step checks the eight feature names and order, selected validation parameters, training target and maturity dates, and candidate keys. The top manifest checks both builds and all registered bytes. Save its SHA-256 and supply it as `--expected-sha256` for subsequent verification.

The expected supervised fit input contains 83,101 mature rows over 167 months. The read-only prediction input contains 35,082 eligible keys over 70 months. New preparation has its own top manifest. The published historical manifest can also be checked by pointing `verify --prepared-root` at `results/oos_engineered_buffer_input_v04` in the original licensed archive and passing its independently recorded SHA-256.
