"""Verified RNP experimental pairs; no new PT schema or model behavior."""
from multiflowdock.data_v2.experimental_pairs import ExperimentalPairAdapter
from multiflowdock.data_v2_candidate.discovery import register_dataset_adapter

register_dataset_adapter(ExperimentalPairAdapter("runs_n_poses_experimental_apo"))
