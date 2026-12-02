"""A .py circuit inside a circuits folder (build_circuit())."""
from scqr.experiments.workloads import qaoa_maxcut
import numpy as np


def build_circuit():
    return qaoa_maxcut(num_qubits=8, layers=2, edge_probability=0.4, rng=np.random.default_rng(4))
