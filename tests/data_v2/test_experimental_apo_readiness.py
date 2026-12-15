import json
from pathlib import Path

from tools.summarize_experimental_apo_readiness import (
    classify_candidate,
    collect_result_dirs,
    summarize_target,
)


def candidate(*, eligible=True, review=False, mapped=None, categories=None,
              overlap=False, candidate_id="c1"):
    comparison = {}
    if mapped is not None:
        comparison["mapped_pocket_occupancy"] = mapped
    return {
        "target_pdb_id": "1abc",
        "candidate_id": candidate_id,
        "sequence_pocket_eligible": eligible,
        "quality": {"alignment_ambiguous": False},
        "comparison": comparison,
        "component_screen": {
            "component_review_required": review,
            "nearby_component_categories": categories or {},
            "substantial_overlap": overlap,
        },
        "other_polymer_neighbors": [],
    }


def test_candidate_readiness_tiers():
    assert classify_candidate(candidate()) == "READY_STRICT_CLEAN_SCREEN"
    assert classify_candidate(candidate(
        review=True,
        mapped={"status": "MAPPED_POCKET_NONPOLYMER_EMPTY", "hits": []},
    )) == "READY_MAPPED_POCKET_EMPTY"
    assert classify_candidate(candidate(
        review=True,
        categories={"METAL_OR_SIMPLE_ION_COFACTOR_REVIEW": ["ZN"]},
    )) == "CONDITIONAL_SIMPLE_COMPONENT_REVIEW"
    assert classify_candidate(candidate(
        review=True,
        categories={"ORGANIC_OR_OTHER_COMPONENT_REVIEW": ["ATP"]},
        overlap=True,
    )) == "REVIEW_ORGANIC_OR_OVERLAPPING_COMPONENT"


def test_collects_base_and_overlay_candidates(tmp_path: Path):
    base = tmp_path / "base"
    overlay = tmp_path / "overlay"
    for root in (base, overlay):
        (root / "targets" / "1abc").mkdir(parents=True)
    (base / "targets" / "1abc" / "reviewed_candidates.jsonl").write_text(
        json.dumps(candidate(eligible=False, candidate_id="old")) + "\n",
        encoding="utf-8",
    )
    (overlay / "targets" / "1abc" / "reviewed_candidates.jsonl").write_text(
        json.dumps(candidate(candidate_id="new")) + "\n",
        encoding="utf-8",
    )
    candidates, results = collect_result_dirs([base, overlay], {"1abc"})
    row = summarize_target("1abc", candidates["1abc"], results["1abc"])
    assert row["candidate_n"] == 2
    assert row["readiness_tier"] == "READY_STRICT_CLEAN_SCREEN"
    assert row["best_candidate_id"] == "new"


def test_incomplete_without_candidate_is_not_counted_ready():
    row = summarize_target(
        "1abc", [], [{"state": "PROCESSING_INCOMPLETE", "errors": ["timeout"]}]
    )
    assert row["readiness_tier"] == "PROCESSING_INCOMPLETE"
    assert row["eligible_candidate_n"] == 0
