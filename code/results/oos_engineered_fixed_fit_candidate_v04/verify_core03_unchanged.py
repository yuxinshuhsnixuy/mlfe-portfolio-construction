"""Verify the existing core authorization and reviewed code without reading model outputs."""

from hashlib import file_digest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RECEIPT = "results/final_targeted_revalidation_v04/Pre_OOS_Review_Receipt.json"
PROTECTED_ENVELOPES = {
    RECEIPT: "4d46407cde4352f0f72e449031990baed1cd3da101d40c99659e68c48c57ecd5",
    "results/formal_oos_approvals/core_03_fit.json": "16e818bb81478db6824ca6e3f8e096b456a56a58919207b13430b4ce1b56c7a4",
    "results/formal_oos_approvals/core_03_predict.json": "45795a3f3c100c90faed23b8656a24195c1c8776d050fd05d8ffdfc18f74378f",
}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify():
    for path, expected in PROTECTED_ENVELOPES.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Core authorization or receipt changed: {path}")
    receipt = json.loads((ROOT / RECEIPT).read_text(encoding="utf-8-sig"))
    for group in ("source_sha256", "research_sha256"):
        for path, expected in receipt[group].items():
            if digest(ROOT / path) != expected:
                raise ValueError(f"Current source or research differs from the 14I receipt: {path}")
    return {
        "scope": "core_03_reviewed_source_and_authorization_hashes_only",
        "read_formal_model_or_performance_outputs": False,
        "core_authorization_and_receipt_sha256": PROTECTED_ENVELOPES,
        "reviewed_source_files_verified": len(receipt["source_sha256"]),
        "reviewed_research_files_verified": len(receipt["research_sha256"]),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
