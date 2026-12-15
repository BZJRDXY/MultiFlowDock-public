from tools.finalize_experimental_apo_pairs import finalize_target
from tools.summarize_experimental_apo_readiness import classify_candidate


def row(tier: str, candidate_id: str):
    base = {
        "target_pdb_id": "1abc",
        "candidate_id": candidate_id,
        "apo_path": "/not/required.cif.gz",
        "sequence_pocket_eligible": True,
        "quality": {"alignment_ambiguous": False},
        "comparison": {},
        "component_screen": {
            "component_review_required": False,
            "nearby_component_categories": {},
            "substantial_overlap": False,
        },
        "other_polymer_neighbors": [],
    }
    if tier == "mapped":
        base["component_screen"]["component_review_required"] = True
        base["comparison"]["mapped_pocket_occupancy"] = {
            "status": "MAPPED_POCKET_NONPOLYMER_EMPTY",
            "hits": [],
        }
    elif tier == "simple":
        base["component_screen"]["component_review_required"] = True
        base["component_screen"]["nearby_component_categories"] = {
            "METAL_OR_SIMPLE_ION_COFACTOR_REVIEW": ["ZN"]
        }
    elif tier == "organic":
        base["component_screen"]["component_review_required"] = True
        base["component_screen"]["substantial_overlap"] = True
        base["component_screen"]["nearby_component_categories"] = {
            "ORGANIC_OR_OTHER_COMPONENT_REVIEW": ["ATP"]
        }
    return base


def test_default_accepts_clean_and_mapped_but_not_simple():
    candidates = [row("simple", "simple"), row("mapped", "mapped")]
    state, selected, _ = finalize_target(
        "1abc", candidates,
        include_simple_components=False,
        require_apo_path_exists=False,
    )
    assert state == "ACCEPTED_EXPERIMENTAL_APO"
    assert selected["candidate_id"] == "mapped"
    assert classify_candidate(selected) == "READY_MAPPED_POCKET_EMPTY"


def test_simple_component_requires_explicit_policy():
    candidates = [row("simple", "simple")]
    state, selected, _ = finalize_target(
        "1abc", candidates,
        include_simple_components=False,
        require_apo_path_exists=False,
    )
    assert state == "CONDITIONAL_SIMPLE_COMPONENT"
    assert selected is None
    state, selected, _ = finalize_target(
        "1abc", candidates,
        include_simple_components=True,
        require_apo_path_exists=False,
    )
    assert state == "ACCEPTED_EXPERIMENTAL_APO"
    assert selected["candidate_id"] == "simple"


def test_organic_overlap_remains_review():
    state, selected, _ = finalize_target(
        "1abc", [row("organic", "organic")],
        include_simple_components=False,
        require_apo_path_exists=False,
    )
    assert state == "REVIEW_REQUIRED"
    assert selected is None
