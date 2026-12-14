"""Build the portable dependency inventory from the team's mounted freeze."""

import argparse
import csv
import json
from pathlib import Path

from frozen_dependencies import ARCHIVE_NAME, FIELDS, SCOPES, digest


AUDIT = Path("results/final_submission_audit_06_v04/Frozen_Source_Hashes.csv")
RAW_PINS = Path("handoff_xinshu/checks/input_sha256.csv")
RAW_DISTRIBUTIONS = Path("WRDS数据_2004-2025/02_股票行情/crsp_distributions_2004_2025.csv.gz")
RAW_AUDIT_PINS = Path("Data Audit 2026-12-08/results/input_fingerprints.csv")
R1 = Path("results/real_data_prepared_v04_r1")
RAW_TUNE = Path("results/raw_models_validation_v04/tune")
XINSHU = Path("team_contributions/Xinshu_Yu/2026-12-10")
PCA = XINSHU / "01_pca_r1/pca"
PCA_ACCEPTANCE = Path("results/team_integration/pca_validation/audit.json")
HISTORY = Path("results/team_integration/handoff_audit/original_sha256_recheck.csv")
CORE = Path("results/formal_oos_v04/core_03")
E = Path("results/formal_oos_engineered_v04")
E_INPUT = Path("results/oos_engineered_buffer_input_v04")
ENGINEERING = Path("results/factor_engineering_v04")
E_TUNE = Path("results/engineered_validation_v04/tune")
EW = Path("results/ew_monthly_repair_v04")
CORE_REVIEW = Path("results/final_targeted_revalidation_v04/Pre_OOS_Review_Receipt.json")
CORE_REPLAY_REVIEW = Path("results/core03_replay_independent_review_v04/Pre_OOS_Review_Receipt.json")
CORE_APPROVALS = {
    "core_03_fit.json": "16e818bb81478db6824ca6e3f8e096b456a56a58919207b13430b4ce1b56c7a4",
    "core_03_predict.json": "45795a3f3c100c90faed23b8656a24195c1c8776d050fd05d8ffdfc18f74378f",
    "core_03_score.json": "32e2870986d864f1c168ded1a0203fae58240b651ab3efb2cadf38529fbde490",
    "core_03_replay_equal.json": "d728244a2acdcfba43f54f5cca019cd7acc37bddd8ac2e0ad3274b9f8fabfac0",
}
E_APPROVALS = (
    ("fixed_fit", "e_01_fit", "E_Fit", "587ae577cf592ab830cecea34b74d4c560e72e86b19ac5e5ccf0ff3e61269070"),
    ("fixed_predict", "e_01_predict", "E_Predict", "f470ac6ba4bb49bddb3cab25ad8450a5a7037db6a0f895866ce58bc2c3077e69"),
    ("rank_ic", "e_01_score", "E_Rank_IC", "02abad698cf9f887ac234bbb687a07c00f2f5e325ca9b3941ed64c7b98accc5e"),
    ("top50_replay", "e_01_replay_equal", "E_Top50_Replay", "2f18a1ce2bb83b0339d91c10a0576e7f6a15a7b2953634b939a11da893946f33"),
    ("buffer_replay", "e_01_replay_buffer", "E_Buffer_Replay", "fd9ffc1b252c896d339a8863d47efa48cecde432ff6d464b56a0ffd25db4b376"),
)
RAW_RIGHTS = "Use your institution's upstream entitlement and applicable terms; exact project copy requires custodian-approved read-only mount."
PROJECT_RIGHTS = "Institutional project use only after custodian and upstream rights check; license-controlled inputs and derived records are excluded from the ZIP."
CONTROL_RIGHTS = "Internal lineage record; retained for read-only inspection. Reproduction runs require new action-specific approval from 01."
IMPACT = {
    "raw-source": "Raw route cannot read this upstream input.",
    "raw-reference": "Byte or row comparison against the historical reference is incomplete.",
    "core-preflight": "Core lineage or a stage-specific preflight cannot be confirmed.",
    "engineered-preflight": "Engineered preparation, archived estimator lineage or a stage-specific preflight cannot be confirmed.",
    "report": "The authorized frozen-results report or its source lineage check is incomplete.",
    "archive-audit": "Historical byte-level audit is incomplete.",
}


def provenance(name, mount):
    path = name.as_posix()
    if mount == "raw":
        if path.startswith("WRDS"):
            provider = ("Kenneth R. French Data Library" if name.name.startswith("ff")
                        else "S&P 500 Total Return export in Xinshu's handoff" if name.name.startswith("sp500tr")
                        else "WRDS / CRSP historical constituents and CIZ")
            return provider, "2026-12-08 handoff, 2004–2025 historical data", "Xinshu Yu", RAW_RIGHTS
        return "Xinshu's original monthly panel or historical market-audit outputs", "2026-12-08 data audit", "Xinshu Yu", PROJECT_RIGHTS
    if path.startswith("handoff_xinshu/") or path.startswith(XINSHU.as_posix()):
        return "Xinshu normalized tables or original handoff", "December 2026 r1/PCA handoff", "Xinshu Yu", PROJECT_RIGHTS
    if path.startswith("results/ew_monthly_repair_v04/"):
        return "Team EW reconstruction and 05 evidence", "2026-12-11 monthly EW freeze", "Rui Geng (archive); 05 settlement evidence", PROJECT_RIGHTS
    if "approvals/" in path or "Review_Receipt" in path:
        return "01 authorization or 06 independent receipt", "December 2026 action-specific approval", "Rui Geng (archive); 01/06 (scope)", CONTROL_RIGHTS
    if "settlement" in path.lower() or name.name == "Settlement_Policy.json":
        return "Team settlement policy and authorized reconciliation evidence", "Phase 14 and core_03 research_v2 freeze", "Rui Geng (archive); 05 settlement evidence", PROJECT_RIGHTS
    if path.startswith(CORE.as_posix()) or path.startswith(E.as_posix()):
        return "Team sealed models, predictions, scores and replay ledgers", "core_03 / e_01 authorized out-of-sample freeze", "Rui Geng", PROJECT_RIGHTS
    if path.startswith((ENGINEERING.as_posix(), E_TUNE.as_posix(), E_INPUT.as_posix())):
        return "Team Engineered 8 preregistered selection and prepared input archive", "v0.4 Engineered 8 development and formal input freeze", "Rui Geng", PROJECT_RIGHTS
    if path == "results/delivery/Xinshu_Validation_r1.zip" or path.startswith((R1.as_posix(), RAW_TUNE.as_posix())):
        return "Rui r1 labeled panel and Raw validation archive", "r1 prepared and fixed parameters freeze", "Rui Geng", PROJECT_RIGHTS
    if path.startswith("results/team_integration/pca_validation/"):
        return "Team acceptance of Xinshu's original PCA handoff", "Phase 13 r1 and PCA acceptance", "Xinshu Yu (PCA); Rui Geng (archive)", PROJECT_RIGHTS
    return "Team audited project lineage", "v0.4 submission freeze and independent review", "Rui Geng", PROJECT_RIGHTS


class Inventory:
    def __init__(self, root, raw):
        self.roots = {"raw": raw, "frozen": root}
        self.entries = {}

    def json(self, path):
        return json.loads((self.roots["frozen"] / path).read_bytes())

    def add(self, name, scopes, reference, sha=None, size=None, mount="frozen"):
        name = Path(name)
        key = mount, name.as_posix()
        if key not in self.entries:
            actual_size, actual_sha = digest(self.roots[mount] / name)
            source, batch, contact, rights = provenance(name, mount)
            self.entries[key] = dict(mount_root=mount, mount_path=name.as_posix(), scopes=set(),
                                     source=source, extraction_batch=batch, contact=contact,
                                     license_conditions=rights, bytes=actual_size, sha256=actual_sha, pin_reference=set())
        row = self.entries[key]
        if (sha is not None and sha != row["sha256"]) or (size is not None and int(size) != row["bytes"]):
            raise ValueError(f"{reference} disagrees with mounted file {name}")
        row["scopes"].update(scopes)
        row["pin_reference"].add(reference)

    def children(self, location, scopes, data, fields=("artifact_sha256",)):
        for field in fields:
            for name, pin in data.get(field, {}).items():
                if not name.endswith(".py"):
                    self.add(location.parent / name, scopes, location.as_posix(), pin)

    def write(self, path):
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for _, original in sorted(self.entries.items()):
                scopes = [scope for scope in SCOPES if scope in original["scopes"]]
                primary = scopes[0]
                command = "python -B submission_tools/frozen_dependencies.py verify --scope " + primary
                command += ' --raw-root "<authorized-raw-root>"' if original["mount_root"] == "raw" else ' --frozen-root "<authorized-project-mount>"'
                writer.writerow({**original, "scopes": ";".join(scopes),
                                 "pin_reference": "; ".join(sorted(original["pin_reference"])),
                                 "preflight_command": command, "missing_impact": " ".join(IMPACT[scope] for scope in scopes)})


def collect_raw(inventory):
    inventory.add(RAW_PINS, ("raw-reference",), "06 accepted 11-input verification; retained input pin table",
                  "23c1f2c017a5e4e8fc13ce6d32094c99cc3c56cbcbe2630fa6a3895783003050")
    with (inventory.roots["frozen"] / RAW_PINS).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = row["relative_path"]
            scopes = ("raw-source", "raw-reference") if path.startswith("WRDS") else ("raw-reference",)
            inventory.add(path, scopes, RAW_PINS.as_posix(), row["sha256"], row["bytes"], "raw")
    with (inventory.roots["raw"] / RAW_AUDIT_PINS).open(encoding="utf-8-sig", newline="") as stream:
        (distributions,) = [row for row in csv.DictReader(stream) if row["input_path"] == RAW_DISTRIBUTIONS.as_posix()]
    inventory.add(RAW_DISTRIBUTIONS, ("raw-source", "raw-reference"), RAW_AUDIT_PINS.as_posix(),
                  distributions["sha256"], distributions["bytes"], "raw")


def collect_audit(inventory):
    root = inventory.roots["frozen"]
    size, _ = digest(root / AUDIT)
    inventory.add(AUDIT, ("archive-audit",), "06 Frozen_Source_Hashes.csv release, 2026-12-11",
                  "9ec69920c31afd44e0cb0f15faeb3988f5354d6bcf614f0e5132f09e721234d2", size)
    with (root / AUDIT).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = Path(row["path"])
            name = path.as_posix()
            group = row["group"]
            if group.endswith("source_sha256") or group == "review_snapshot" or path.suffix == ".py":
                continue
            scopes = {"archive-audit"}
            if path.is_relative_to(CORE):
                scopes.add("report")
            if path.is_relative_to(E):
                scopes.add("engineered-preflight")
                if not path.is_relative_to(E / "e_01"):
                    scopes.add("report")
            if group in {"engineered_score_inputs", "engineered_replay_inputs", "buffer_replay_inputs",
                         "engineered_replay_settlement_sha256", "buffer_replay_settlement_sha256",
                         "ew_inputs", "ew_report_files"} or path.is_relative_to(EW):
                scopes.add("report")
            if name.startswith("handoff_xinshu/data/"):
                scopes.update(("raw-reference", "core-preflight", "engineered-preflight"))
            if path.is_relative_to(R1):
                scopes.update(("raw-reference", "core-preflight", "engineered-preflight"))
            inventory.add(path, scopes, AUDIT.as_posix(), row["expected_sha256"])


def collect_core(inventory):
    scope = ("core-preflight",)
    root = inventory.roots["frozen"]
    history_pin = "31bb348f4a6db164b94f089c849061db4d0127666b516c9dd137bc911e50a7ae"
    inventory.add(HISTORY, scope, "pre_oos_audit.manifests PHASE13_HASH_LIST_SHA256", history_pin)
    with (root / HISTORY).open(encoding="utf-8-sig", newline="") as stream:
        history = {item["path"]: item for item in csv.DictReader(stream)}
    for directory, names in [
        (RAW_TUNE, ("fit_audit.csv", "validation_scores.csv", "validation_monthly.csv", "candidate_estimator_parameters.json")),
        (PCA, ("fit_audit.csv", "validation_monthly.csv", "validation_scores.csv", "pca_diagnostics.csv", "pca_loadings.csv")),
    ]:
        for name in names:
            path = directory / name
            row = history[path.as_posix()]
            if row["unchanged"] != "True":
                raise ValueError(f"Changed Phase 13 evidence: {path}")
            inventory.add(path, scope, HISTORY.as_posix(), row["sha256_after"], row["bytes_after"])
    for directory, seal in [
        (RAW_TUNE, "90a045c58abb9671b60e98c0d411f1fc230ca9dc95f160944cd44c1c6a9ed6ae"),
        (PCA, "49cd8f12c681742948ac6f02ed7cf7c91384225b8e149443f1ee0042e0cd0712"),
    ]:
        path = directory / "manifest.json"
        inventory.add(path, scope, "pre_oos_audit.manifests ARCHIVES", seal)
        inventory.add(directory / "predictions.csv", scope, path.as_posix(), inventory.json(path)["predictions_sha256"])
    inventory.add(PCA_ACCEPTANCE, scope, "pre_oos_audit.manifests PCA_ACCEPTANCE_SHA256",
                  "d1880f64130258e2e61c2af1d2bd07924cebedcffc722c3d7bb30be2c342353d")
    acceptance = inventory.json(PCA_ACCEPTANCE)
    inventory.add("results/delivery/Xinshu_Validation_r1.zip", scope, PCA_ACCEPTANCE.as_posix(), acceptance["rui_frozen_archive_sha256"])
    pca_archives = list((root / XINSHU / "originals").glob("*PCA*.zip"))
    if len(pca_archives) != 1:
        raise ValueError("Expected one original PCA handoff ZIP")
    inventory.add(pca_archives[0].relative_to(root), scope, PCA_ACCEPTANCE.as_posix(), acceptance["pca_handoff_archive_sha256"])
    prepared = R1 / "manifest.json"
    inventory.add(prepared, ("raw-reference", *scope, "engineered-preflight"), "pre_oos_audit.manifests R1_SHA256",
                  "48c80ac21cb6275f4867630d2dcaddb0d27d0cc454d6e9e0139d2b515089ab1b")
    inventory.children(prepared, ("raw-reference", *scope, "engineered-preflight"), inventory.json(prepared))
    for name, seal in CORE_APPROVALS.items():
        path = Path("results/formal_oos_approvals") / name
        inventory.add(path, scope, "01 Master Plan accepted authorization digest", seal)
    for path, seal in [
        (CORE_REVIEW, "4d46407cde4352f0f72e449031990baed1cd3da101d40c99659e68c48c57ecd5"),
        (CORE_REPLAY_REVIEW, "933fce1bd34c59654d628198f34d7927b1598294dcbc6455d63f7b19ff015b0f"),
    ]:
        inventory.add(path, scope, "01 Master Plan accepted 06 receipt digest", seal)
        record = inventory.json(path)
        for group in ("input_sha256", "research_sha256", "replay_policy_sha256"):
            for name, pin in record[group].items():
                inventory.add(name, scope, path.as_posix(), pin)
        inventory.children(path, scope, record)


def collect_engineered(inventory):
    scope = ("engineered-preflight",)
    for stage, approval, receipt, pin in E_APPROVALS:
        folder = Path(f"results/oos_engineered_{stage}_candidate_v04")
        path = folder / "approvals" / f"{approval}.json"
        inventory.add(path, scope, "01 Master Plan accepted authorization digest", pin)
        inventory.add(folder / "reviews" / f"{receipt}_Review_Receipt_06.json", scope, path.as_posix(),
                      inventory.json(path)["review_sha256"])
    path = E_INPUT / "Input_Preparation_Manifest.json"
    record = inventory.json(path)
    for name, pin in record["artifact_sha256"].items():
        # These are historical source snapshots. Current versions are carried in the code package.
        if not name.endswith(".py"):
            inventory.add(E_INPUT / name, scope, path.as_posix(), pin)
    frozen = ENGINEERING / "screening/frozen_features.json"
    release = ENGINEERING / "final/manifest.json"
    final = inventory.json(release)
    original = inventory.json(frozen)
    inventory.add(release, scope, "Observed bytes of the current authorized Engineered 8 archive")
    inventory.add(frozen, scope, release.as_posix(), final["frozen_features_sha256"])
    inventory.add(ENGINEERING / "Factor_Engineering_Research_Plan.md", scope, frozen.as_posix(),
                  original["inputs"]["research_plan_sha256"])
    inventory.children(frozen, scope, original, ("screening_sha256",))
    inventory.add(release.parent / "features/engineered_features_train_validation.csv", scope, release.as_posix(),
                  final["artifacts_sha256"]["features/engineered_features_train_validation.csv"])
    path = E_TUNE / "manifest.json"
    inventory.children(path, scope, inventory.json(path))
    inventory.add("results/pre_oos_audit_v04/Leakage_Training_Windows.csv", scope,
                  "Observed bytes of the accepted Phase 14 leakage window crosscheck")


def collect_report_sources(inventory):
    report = ("report",)
    result = EW / "EW_Reconciliation_Manifest.json"
    for name, pin in inventory.json(result)["source_sha256"].items():
        inventory.add(name, report, result.as_posix(), pin)
    core = CORE / "replay_research_v2_equal/complete/manifest.json"
    market = inventory.json(core)["request"]["market_sha256"]
    inventory.add("handoff_xinshu/data/benchmark_daily.csv.gz", report, core.as_posix(), market["benchmark_daily"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-root", type=Path, default=Path.cwd())
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.frozen_root.resolve()
    inventory = Inventory(root, (args.raw_root or root / ARCHIVE_NAME).resolve())
    for collect in (collect_raw, collect_audit, collect_core, collect_engineered, collect_report_sources):
        collect(inventory)
    inventory.write(args.out)
    print(f"Recorded {len(inventory.entries)} dependency files in {args.out}.")


if __name__ == "__main__":
    main()
