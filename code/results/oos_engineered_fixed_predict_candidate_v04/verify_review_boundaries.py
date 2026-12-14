"""Verify previously approved sources and artifacts without loading predictors."""

import json
from hashlib import file_digest
from pathlib import Path

from results.oos_engineered_fixed_fit_candidate_v04.verify_core03_unchanged import (
    verify as verify_core_review,
)


ROOT = Path(__file__).resolve().parents[2]
FIT = "results/formal_oos_engineered_v04/e_01"
CORE = "results/formal_oos_v04/core_03/predictions"
INPUT = "results/oos_engineered_buffer_input_v04"
ACCEPTED_HASHES = {
    f"{FIT}/manifest.json": "51955c01ba5a300fa83d5ec42c114bf443f7333709356c82e7c07ff3fac48a90",
    f"{FIT}_fit_external_receipt.json": "666b7959bf1218cc2ac07ba2341a1276c3d491180b1a77d8d5aad04d7b71e018",
    f"{CORE}/manifest.json": "6176c5a3e914701fa928949d6aed4962a5c08c268174e786122b9af0d9da3e96",
    f"{CORE}/predictions.csv": "b9b76d1229fdd75b0f6620aaf4a0a55fce2487ad771701c4ceb21878a91404a4",
    f"{INPUT}/Input_Preparation_Manifest.json": "a72eb79405407aff636d348a0fa920094350334e8eb639723b8ad3b7f10dcf06",
    f"{INPUT}/features/engineered_features_oos_70_months.csv": "dca234ed235b387bd37fca6ab9ae6261856bf1b431207bdfee623c2cd04024f1",
    f"{INPUT}/features/engineered_oos_schedule.csv": "0f86b3e5e6831301908d9f3dd6b7e3fa15590b4201be10afd0624127347b5f99",
}


def verify_hash(relative_path: str, expected: str) -> str:
    with (ROOT / relative_path).open("rb") as handle:
        actual = file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Accepted SHA-256 mismatch: {relative_path}")
    return actual


def read_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8-sig"))


def verify() -> dict:
    core_review = verify_core_review()
    hashes = {path: verify_hash(path, digest) for path, digest in ACCEPTED_HASHES.items()}
    batch = read_json(f"{FIT}/manifest.json")
    receipt = read_json(f"{FIT}_fit_external_receipt.json")
    models = batch["models"]
    if (batch["stage"], set(models), receipt["batch_manifest_sha256"]) != (
        "complete_fit_fixed", {"E1", "E2", "E3"}, hashes[f"{FIT}/manifest.json"],
    ):
        raise ValueError("The accepted fit batch and external receipt disagree")
    for model, expected_manifest in models.items():
        relative_manifest = f"{FIT}/{model}/manifest.json"
        hashes[relative_manifest] = verify_hash(relative_manifest, expected_manifest)
        manifest = read_json(relative_manifest)
        model_hash = manifest["artifact_sha256"]
        receipt_model = receipt["models"][model]
        if (manifest["model"], expected_manifest, model_hash) != (
            model, receipt_model["manifest_sha256"], receipt_model["model_joblib_sha256"],
        ):
            raise ValueError(f"Fit manifest and receipt disagree: {model}")
        relative_model = f"{FIT}/{model}/model.joblib"
        hashes[relative_model] = verify_hash(relative_model, model_hash)
    return {
        "scope": "existing_core03_and_e01_artifact_hashes",
        "core_review": core_review,
        "verified_sha256": hashes,
        "parsed_prediction_score_columns": False,
        "deserialized_model_artifacts": False,
        "ran_prediction": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
