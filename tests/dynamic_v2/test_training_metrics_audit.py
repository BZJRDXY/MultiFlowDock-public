import json
import sys

from scripts import audit_dynamic_v2_training_metrics as entry


def test_training_metrics_audit_reports_updates_and_completion(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.jsonl"
    rows = []
    for step in (10, 20):
        rows.append({
            "epoch": 0,
            "step": step,
            "loss": 2.0 / step,
            "grad_norm": 2.0,
            "head_grad_norm": {name + "_head": 0.5 for name in entry.SIX_DOF},
            "head_update_norm": {name + "_head": 0.01 for name in entry.SIX_DOF},
            "time_bucket_counts_rank0_cumulative": {
                "exact_zero": step // 10,
                "positive_le_0p05": 0,
                "above_0p05": step // 10,
            },
            "velocity_amplitude_alignment": {
                name: {
                    "prediction_rms": 0.5,
                    "target_rms": 1.0,
                    "cosine": 0.25,
                    "scalar_sign_agreement": 0.5,
                }
                for name in entry.SIX_DOF
            },
            "step_elapsed_sec": 1.0,
            "cuda_peak_allocated_bytes": 1024,
            **{name: 1.0 / step for name in entry.SIX_DOF},
        })
    metrics.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", [
        "audit", "--metrics", str(metrics), "--output", str(output),
        "--expected-final-step", "20", "--window", "1",
    ])
    assert entry.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "HEALTHY_EXECUTION"
    assert report["last_logged_step"] == 20
    assert report["gradient"]["preclip_above_clip_fraction"] == 1.0
    assert report["head_health"]["lig_rotation_head"]["nonzero_update_fraction"] == 1.0
    assert report["losses"]["loss"]["trend"]["last_over_first"] == 0.5


def test_missing_metrics_are_not_healthy(tmp_path, monkeypatch):
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"step": 2040}\n', encoding="utf-8")
    output = tmp_path / "audit.json"
    monkeypatch.setattr(sys, "argv", ["audit", "--metrics", str(metrics), "--output", str(output), "--expected-final-step", "2040"])
    entry.main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "REVIEW_REQUIRED"
    assert report["warnings"][0].startswith("insufficient_metric_evidence:")
