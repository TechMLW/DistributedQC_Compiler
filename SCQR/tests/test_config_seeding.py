import numpy as np
import pytest

from scqr.config import SCQRConfig, ValueRange
from scqr.errors import ConfigurationError
from scqr.seeding import SeedManager


def test_default_config_validates():
    cfg = SCQRConfig().validate()
    assert cfg.congestion.trigger_level == pytest.approx(0.60)
    assert cfg.scqr.policy_name == "scqr"


def test_unknown_key_rejected():
    with pytest.raises(ConfigurationError, match="unknown key"):
        SCQRConfig.from_dict({"routing": {"k_pathz": 3}})


def test_scalar_range_and_overrides():
    cfg = SCQRConfig.from_dict({"network": {"link_capacity": 5}})
    assert cfg.network.link_capacity == ValueRange(5, 5)
    cfg2 = cfg.with_overrides({"scqr.selective": False, "qpus.count": 6})
    assert cfg2.scqr.policy_name == "global" and cfg2.qpus.count == 6
    assert cfg.qpus.count == 4  # original untouched
    with pytest.raises(ConfigurationError):
        cfg.with_overrides({"nope.value": 1})


def test_invalid_values_rejected():
    with pytest.raises(ConfigurationError):
        SCQRConfig.from_dict({"congestion": {"threshold": 1.5}})
    with pytest.raises(ConfigurationError):
        SCQRConfig.from_dict({"simulation": {"mode": "magic"}})


def test_config_roundtrip():
    cfg = SCQRConfig.from_dict({"qpus": {"count": 5}, "scqr": {"objective": {"latency": 0.7}}})
    again = SCQRConfig.from_dict(cfg.to_dict())
    assert again == cfg
    assert again.scqr.objective.latency == 0.7


def test_seed_streams_are_reproducible_and_independent():
    a, b = SeedManager(7), SeedManager(7)
    x = a.generator("topology").random(5)
    # order of stream requests does not matter
    b.generator("partition").random(3)
    y = b.generator("topology").random(5)
    assert np.allclose(x, y)
    z = a.generator("partition").random(5)
    assert not np.allclose(x, z)
    assert SeedManager(8).generator("topology").random() != SeedManager(7).generator("topology").random()
    assert a.int_seed("qiskit") == SeedManager(7).int_seed("qiskit")
    assert "topology" in a.describe()["streams"]
