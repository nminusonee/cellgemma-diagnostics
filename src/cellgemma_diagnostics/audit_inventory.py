"""Audit 0: Corpus inventory accounting & SHA-256 manifest verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


FORBIDDEN_SUMMARY_KEYS = {
    "summary",
    "summaries",
    "aggregated",
    "synergy",
    "synergy_deltas",
    "ground_truth_validation",
    "part1_summary",
    "part2_summary",
    "key_insights",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_inventory_audit(repo_root: Path) -> dict[str, Any]:
    """Verify SHA-256 manifest integrity and recompute exact corpus run counts."""
    manifest_path = repo_root / "data" / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    checksum_mismatches: list[str] = []
    forbidden_key_violations: list[str] = []
    by_file: list[dict[str, Any]] = []

    decoder_totals: dict[str, dict[str, int]] = {
        "tahoe": {"files": 0, "executed": 0, "skipped": 0, "slots": 0},
        "k562": {"files": 0, "executed": 0, "skipped": 0, "slots": 0},
        "dong": {"files": 0, "executed": 0, "skipped": 0, "slots": 0},
        "rollout": {"files": 0, "executed": 0, "skipped": 0, "slots": 0},
    }

    total_executed = 0
    total_skipped = 0
    total_slots = 0

    for entry in manifest["runs"]:
        fpath = repo_root / entry["path"]
        actual_sha = sha256_file(fpath)
        if actual_sha != entry["sha256"]:
            checksum_mismatches.append(entry["path"])

        raw = json.loads(fpath.read_text(encoding="utf-8"))
        for fk in FORBIDDEN_SUMMARY_KEYS:
            if fk in raw:
                forbidden_key_violations.append(f"{entry['path']}:{fk}")
        for sub in ("stage_a", "stage_b"):
            if sub in raw and isinstance(raw[sub], dict):
                for fk in FORBIDDEN_SUMMARY_KEYS:
                    if fk in raw[sub]:
                        forbidden_key_violations.append(f"{entry['path']}:{sub}.{fk}")

        dec = entry["decoder"]
        executed = 0
        skipped = 0
        slots = 0

        if "stage_a" in raw and "stage_b" in raw:
            executed = len(raw["stage_a"]["records"]) + len(raw["stage_b"]["records"])
            slots = executed
            decoder_totals["tahoe"]["files"] += 1
            decoder_totals["tahoe"]["executed"] += executed
            decoder_totals["tahoe"]["slots"] += slots
        elif "part1_records" in raw and "part2_records" in raw:
            p1 = len(raw["part1_records"])
            p2 = len(raw["part2_records"])
            executed = p1 + p2
            slots = executed
            decoder_totals["tahoe"]["files"] += 1
            decoder_totals["tahoe"]["executed"] += p1
            decoder_totals["tahoe"]["slots"] += p1
            decoder_totals["dong"]["executed"] += p2
            decoder_totals["dong"]["slots"] += p2
        elif "records" in raw:
            executed = len(raw["records"])
            slots = executed
            bucket = "tahoe" if dec == "tahoe" else "dong"
            decoder_totals[bucket]["files"] += 1
            decoder_totals[bucket]["executed"] += executed
            decoder_totals[bucket]["slots"] += slots
        elif "runs" in raw:
            executed = len(raw["runs"])
            slots = executed
            decoder_totals["k562"]["files"] += 1
            decoder_totals["k562"]["executed"] += executed
            decoder_totals["k562"]["slots"] += slots
        elif "trajectories" in raw:
            for traj in raw["trajectories"]:
                for step in traj.get("history", []):
                    for side in ("tumor", "tcell"):
                        slots += 1
                        if step.get(side, {}).get("gen_tokens", 0) > 0:
                            executed += 1
                        else:
                            skipped += 1
            decoder_totals["rollout"]["files"] += 1
            decoder_totals["rollout"]["executed"] += executed
            decoder_totals["rollout"]["skipped"] += skipped
            decoder_totals["rollout"]["slots"] += slots

        total_executed += executed
        total_skipped += skipped
        total_slots += slots

        by_file.append({
            "file": entry["path"],
            "decoder": dec,
            "executed_generations": executed,
            "skipped_zero_token_turns": skipped,
            "scheduled_slots": slots,
            "bytes": fpath.stat().st_size,
        })

    for section in ("controls", "ground_truth"):
        for entry in manifest[section]:
            key = "path" if "path" in entry else "file"
            fpath = repo_root / entry[key]
            if sha256_file(fpath) != entry["sha256"]:
                checksum_mismatches.append(entry[key])
            if section == "ground_truth":
                raw_gt = json.loads(fpath.read_text(encoding="utf-8"))
                if isinstance(raw_gt, dict):
                    for fk in FORBIDDEN_SUMMARY_KEYS:
                        if fk in raw_gt:
                            forbidden_key_violations.append(f"{entry[key]}:{fk}")

    return {
        "n_run_files": len(manifest["runs"]),
        "n_control_files": len(manifest["controls"]),
        "n_ground_truth_files": len(manifest["ground_truth"]),
        "executed_generations": total_executed,
        "skipped_zero_token_turns": total_skipped,
        "scheduled_slots": total_slots,
        "checksum_mismatches": checksum_mismatches,
        "forbidden_key_violations": forbidden_key_violations,
        "by_decoder": decoder_totals,
        "by_file": by_file,
    }
