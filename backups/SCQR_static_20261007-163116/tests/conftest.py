import logging

import pytest


@pytest.fixture(autouse=True)
def _quiet_scqr_logs():
    """Keep test output readable; individual tests may raise the level."""
    logging.getLogger("scqr").setLevel(logging.ERROR)
    yield
