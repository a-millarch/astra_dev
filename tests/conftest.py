"""Shared fixtures for the ``astra.datacheck`` tests.

All data is synthetic (``astra.datacheck.synthetic``): random hex identifiers,
timestamps in 2030. Profiles are cached per session because building one
takes a few seconds.
"""

import logging

import pytest


@pytest.fixture(scope="session")
def dc_cfg():
    from astra.utils import cfg
    return cfg


@pytest.fixture(scope="session")
def dc_profile(dc_cfg):
    """Factory: ``dc_profile(tables, label) -> (profile, inputs)``."""
    from astra.datacheck import synthetic as syn
    from astra.datacheck.loaders import build_realtime_inputs
    from astra.datacheck.profile import profile_dataset

    def make(tables, label="p", **kwargs):
        previous = logging.root.manager.disable
        logging.disable(logging.WARNING)
        try:
            inputs = build_realtime_inputs(tables, dc_cfg, metadata=syn.SYNTHETIC_METADATA, **kwargs)
            return profile_dataset(inputs, dc_cfg, label), inputs
        finally:
            logging.disable(previous)
    return make


@pytest.fixture(scope="session")
def dc_reference(dc_profile):
    """Reference profile: 900 trauma admissions over 540 days."""
    from astra.datacheck import synthetic as syn
    profile, _ = dc_profile(syn.make_raw_tables(900, 120, seed=11, days=540), "reference")
    return profile


@pytest.fixture(scope="session")
def dc_candidate_tables():
    """Unperturbed candidate tables: 300 trauma admissions over 180 days."""
    from astra.datacheck import synthetic as syn
    return syn.make_raw_tables(300, 60, seed=12, days=180)
