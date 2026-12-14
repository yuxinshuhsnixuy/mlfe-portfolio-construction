> **Scope.** This erratum accompanies the original private submission. The ZIP, CSV inventory and result archives are excluded from the public repository.

# Final Project Reproduction Notes for Engineered 8

This note accompanies `Final_Project_Code.zip` (v0.4.1). Its SHA-256 is `6b1bd3fcb33db6a8193a8348aded60650ad3558960491d5d736b758f86306df0`.

Follow `submission_tools/Engineered_Inputs.md` in the extracted code package. After mounting the files tagged `engineered-preflight` in `submission_tools/Frozen_Dependencies.csv`, mount these two additional manifests from the authorized frozen archive. Keep the original project-relative paths.

| Project-relative path | Expected SHA-256 |
|---|---|
| `results/oos_engineered_buffer_input_v04/Input_Preparation_Manifest.json` | `a72eb79405407aff636d348a0fa920094350334e8eb639723b8ad3b7f10dcf06` |
| `results/engineered_validation_v04/tune/manifest.json` | `0b220f75240daf832e744ba4180a2e3688dcf1ce74d3c58b72e3e2781987f833` |

Run this PowerShell block from the extracted project root with the locked Python environment active. It checks the two supplemental files, verifies the tagged dependencies, and runs the read-only Engineered fit input preflight.

```powershell
$expected = [ordered]@{
    'results/oos_engineered_buffer_input_v04/Input_Preparation_Manifest.json' = 'a72eb79405407aff636d348a0fa920094350334e8eb639723b8ad3b7f10dcf06'
    'results/engineered_validation_v04/tune/manifest.json' = '0b220f75240daf832e744ba4180a2e3688dcf1ce74d3c58b72e3e2781987f833'
}
foreach ($entry in $expected.GetEnumerator()) {
    $actual = (Get-FileHash -LiteralPath $entry.Key -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
    if ($actual -cne $entry.Value) { throw "SHA-256 mismatch for $($entry.Key)" }
    Write-Output "$actual  $($entry.Key)"
}

python -B submission_tools/frozen_dependencies.py verify --scope engineered-preflight --frozen-root .
if ($LASTEXITCODE -ne 0) { throw 'Engineered dependency verification failed.' }

python -B -m results.oos_engineered_fixed_fit_candidate_v04.fit_fixed audit-inputs
if ($LASTEXITCODE -ne 0) { throw 'Engineered fit input preflight failed.' }
```

Independent reviewer 06 verified that these two additions to the tagged mount were sufficient to rebuild the Engineered features and supervised input, generate the new top-level preparation manifest, and verify that manifest. For read-only checks on other formal entry points, use the full authorized mount or the union of dependencies required by the specific stage.

Include this note in the outer course submission ZIP alongside the original code ZIP. Keep restricted inputs, settlement evidence, and authorization records in the approved environment.
