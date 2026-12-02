"""SCQR: Selective Congestion-Triggered Qubit Rerouting.

Research framework for executing Qiskit circuits on simulated distributed QPUs::

    from scqr import SCQREngine
    engine = SCQREngine.from_config("configs/default.yaml")
    result = engine.run(circuit)
"""

from scqr.config import SCQRConfig
from scqr.engine import POLICIES, PreparedWorkload, SCQREngine
from scqr.errors import SCQRError
from scqr.result import SCQRResult

__all__ = ["SCQREngine", "SCQRConfig", "SCQRResult", "PreparedWorkload", "POLICIES", "SCQRError"]
__version__ = "0.1.0"
