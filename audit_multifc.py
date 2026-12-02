
import json
from pathlib import Path
from collections import Counter

ROOT = Path(
    "data/external/fact_checking/"
    "domain-adaptation-datasets-for-fact-checking-main/MultiFC"
)

CLAIMS_FILE = ROOT / "claims"
EVIDENCE_FILE = ROOT / "evidence" / "evidence"


def read_jsonl(path):
    records = []
    bad_lines = 0

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                bad_lines += 1
                print(f"Invalid JSON in {path}, line {line_no}: {e}")

    return records, bad_lines


def main():
    claims, bad_claim_lines = read_jsonl(CLAIMS_FILE)
    evidence, bad_evidence_lines = read_jsonl(EVIDENCE_FILE)

    claim_ids = {str(c.get("id", "")) for c in claims}
    evidence_ref_ids = [
        str(e.get("ref_id", "")) for e in evidence
    ]

    matched = sum(ref in claim_ids for ref in evidence_ref_ids)
    unmatched = len(evidence) - matched

    claim_domains = Counter(
        c.get("domain", "missing") for c in claims
    )
    claim_labels = Counter(
        c.get("label", "missing") for c in claims
    )

    evidence_lengths = [
        len(str(e.get("text", "")).strip()) for e in evidence
    ]
    missing_evidence_text = sum(length == 0 for length in evidence_lengths)

    print("\n=== MultiFC Dataset Audit ===")
    print(f"Claims: {len(claims):,}")
    print(f"Evidence records: {len(evidence):,}")
    print(f"Evidence linked to a known claim: {matched:,}")
    print(f"Evidence with unmatched ref_id: {unmatched:,}")
    print(f"Claims with invalid JSON lines: {bad_claim_lines}")
    print(f"Evidence with invalid JSON lines: {bad_evidence_lines}")
    print(f"Evidence with empty text: {missing_evidence_text:,}")

    print("\nClaim domains:")
    for domain, count in claim_domains.most_common():
        print(f"  {domain}: {count:,}")

    print("\nClaim label counts (audit only; not retrieval features):")
    for label, count in claim_labels.most_common():
        print(f"  {label}: {count:,}")

    if evidence_lengths:
        print("\nEvidence text lengths:")
        print(f"  Minimum: {min(evidence_lengths):,}")
        print(f"  Median: {sorted(evidence_lengths)[len(evidence_lengths)//2]:,}")
        print(f"  Maximum: {max(evidence_lengths):,}")

    print("\nAudit complete. Original files were not modified.")


if __name__ == "__main__":
    main()