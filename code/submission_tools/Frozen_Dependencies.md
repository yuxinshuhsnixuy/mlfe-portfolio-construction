# Obtain and verify the frozen inputs

The submission includes the metadata-only `Frozen_Dependencies.csv` (excluded from this public repository). Each row gives the expected bytes and SHA-256, provenance, release batch, contact, license conditions, relative mount path, a read-only preflight command and the impact of a missing file. The `pin_reference` column identifies the accepted manifest or inspection record behind the expected digest. Where the historical sources did not independently publish a pin, that column states that the digest was measured from the authorized mounted release.

## Access and custody

| Needed material | Contact and authorized source | Mount |
|---|---|---|
| Nine upstream raw inputs including CRSP membership, security history, CIZ daily, monthly, delisting and distributions data, French factors/SIC mapping and the market total-return export | Xinshu Yu identifies the original 2004–2025 exports in the 2026-12-08 data-audit handoff. Readers obtain the necessary services through their own institutional accounts and observe the source licenses. | Set `--raw-root` to the directory directly containing `WRDS数据_2004-2025/`. Preserve the named subdirectories. |
| Three archived December 8 reproduction references and the four normalized tables | Xinshu Yu identifies the raw and normalized releases. Data custodians confirm retrospective access to exact historical bytes. | Mount each `raw` or `frozen` row at its stated path in that root. The normalized tables live under `handoff_xinshu/data/` in the frozen root. |
| r1 labeled panel, Raw and Engineered artifacts, core/E/Buffer predictions and ledgers, monthly EW and settlement lineage | Rui Geng coordinates the project's frozen release. For event evidence, Rui confirms the version with 05 and the data custodian. | Set `--frozen-root` to an approved read-only mirror of the project layout. Preserve `results/` paths and the stated root spec paths. |
| PCA acceptance, original PCA ZIP and original Rui r1 ZIP | Xinshu Yu confirms the original PCA release. Rui Geng confirms the exact historical r1 ZIP and its preparation lineage. | The ZIP paths are whole archive files and their own digests. The separately listed PCA validation artifacts have their own mount paths. |
| 01 scope decisions and 06 review receipts | Rui Geng coordinates access through 01/06. Historical receipt and approval digests are lineage evidence. | Preserve original review and approval paths for approved internal verification. 01 must separately approve new formal execution. |

Access to an upstream source confirms an entitlement to fetch data under its terms. Exact historical versions require separate confirmation by the data custodian. Use an approved read-only environment for restricted inputs. A fresh download may reflect corrections, a new vintage, export options, gzip headers or different line endings. Run the checks before treating any newly created file as the accepted historical input.

The submission ZIP contains code, synthetic tests and distributable summaries. The mounted upstream inputs, security-level artifacts, restricted evidence, model archives containing sensitive material, historical full-panel ZIPs and historical approval files stay with the approved custodian. The dependency table supplies paths and hashes without delivering the file contents. The public summary route can be used without a restricted mount.

## Read-only preflight

Run from the extracted code directory. Use fresh output paths for any optional verification records.

```powershell
python -B submission_tools/frozen_dependencies.py verify --scope raw-source --raw-root "<approved-raw-root>"
python -B submission_tools/frozen_dependencies.py verify --scope raw-reference --raw-root "<approved-raw-root>" --frozen-root "<approved-frozen-root>"
python -B submission_tools/frozen_dependencies.py verify --scope report --frozen-root "<approved-frozen-root>"
python -B submission_tools/frozen_dependencies.py verify --scope core-preflight --frozen-root "<approved-frozen-root>"
python -B submission_tools/frozen_dependencies.py verify --scope engineered-preflight --frozen-root "<approved-frozen-root>"
python -B submission_tools/frozen_dependencies.py verify --scope all --frozen-root "<approved-frozen-root>" --raw-root "<approved-raw-root>" --json-out "<new-verification.json>"
```

- `raw-source` verifies the nine upstream files read by the raw route. `raw-reference` adds historical data and the r1 table-reference files used in the raw rebuild comparison.
- `report` verifies the full report recompilation dependencies, including the frozen ledgers, reference forecasts, r1, the benchmark daily marks, the EW repair input and the relevant settlement evidence. The source mounts may also need to contain matching copies of the pinned research specs and EW builder for lineage verification.
- `core-preflight` and `engineered-preflight` are byte inventories covering multiple formal stages. Run the stage-specific entry point separately for execution or approval checks. Updated submission source cannot inherit the old code hash bindings.
- `archive-audit` covers the frozen runtime artifacts indexed by 06. Paths for historical source revisions are recorded in sealed manifests rather than recopied over the current submission sources. Data and archive pin checks are distinct from the research-semantic and source checks in the entry points.

The command exits nonzero for wrong bytes, inaccessible files or missing input. For partial-access inventory inspection, add `--allow-missing`; the output still records `status: incomplete` when any expected file is absent. Use a fresh output folder for processing steps to preserve the mounts.

The team can recreate the dependency table in its approved workspace with `python -B submission_tools/build_frozen_inventory.py --frozen-root "<approved-frozen-root>" --raw-root "<approved-raw-root>" --out "<new-table.csv>"`. The generator compares known pins to the mounted bytes before writing the table. It requires the independently produced 06 inventory, preserved input pins and official stage manifests at the indicated paths.
