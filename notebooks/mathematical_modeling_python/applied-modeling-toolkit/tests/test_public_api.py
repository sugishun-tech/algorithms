import applied_modeling as am


def test_public_version_and_subpackages():
    assert am.__version__ == "0.1.0"
    assert am.optimization is not None
    assert am.dynamics is not None
    assert am.probability is not None
    assert am.stochastic is not None
    assert am.simulation is not None
    assert am.pde is not None
