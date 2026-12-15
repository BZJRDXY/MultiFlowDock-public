from multiflowdock.data_v2_candidate.discovery import (
    DatasetKind,
    DiscoveryReason,
    iter_candidate_records,
)


def test_dataset_aware_discovery_reason_codes(synthetic_roots):
    a2m = iter_candidate_records(
        synthetic_roots["apo2mol"], dataset=DatasetKind.APO2MOL, release="fixture"
    )
    by_id = {x.raw_sample_id: x for x in a2m}
    assert by_id["good_a2m"].reason_code == DiscoveryReason.OK.value
    assert by_id["ambiguous_ligand"].reason_code == DiscoveryReason.AMBIGUOUS_LIGAND.value
    assert by_id["missing_holo"].reason_code == DiscoveryReason.MISSING_HOLO.value

    apob = iter_candidate_records(
        synthetic_roots["apobind"], dataset=DatasetKind.APOBIND, release="fixture"
    )
    by_id = {x.raw_sample_id: x for x in apob}
    assert by_id["1abc"].reason_code == DiscoveryReason.OK.value
    assert by_id["2abc"].reason_code == DiscoveryReason.OK.value
    assert by_id["2abc"].holo_candidate.endswith("2abc_protein_nowat.pdb")
    assert by_id["3abc"].reason_code == DiscoveryReason.WRONG_NAMED_LIGAND_ONLY.value
    assert by_id["1abc"].apo_candidate.endswith("1abc_apo.pdb")
    assert by_id["1abc"].apo_added_candidate.endswith("1abc_apo_added.pdb")


def test_candidate_sample_uid_explicitly_not_production_promotable(synthetic_roots):
    records = iter_candidate_records(
        synthetic_roots["apobind"], dataset=DatasetKind.APOBIND, release="fixture"
    )
    record = {x.raw_sample_id: x for x in records}["1abc"]
    assert record.component_identity == "raw-ligand-file-role:1abc_ligand.sdf"
    assert record.component_identity_kind == "RAW_LIGAND_FILE_ROLE_CANDIDATE"
    assert record.sample_uid_status == "CANDIDATE_ONLY_COMPONENT_AUTHORITY_UNRESOLVED"

    apo2mol = iter_candidate_records(
        synthetic_roots["apo2mol"], dataset=DatasetKind.APO2MOL, release="fixture"
    )
    apo_record = {x.raw_sample_id: x for x in apo2mol}["good_a2m"]
    assert apo_record.component_identity == "CANDIDATE_SINGLE_LIGAND_SLOT"
    assert apo_record.component_identity_kind == (
        "DATASET_SINGLE_LIGAND_SLOT_CANDIDATE"
    )
