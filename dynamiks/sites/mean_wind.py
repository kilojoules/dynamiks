import numpy as np
from py_wake.site.shear import Shear as PyWakeShear


class MeanWind():
    ""


class ConstantWindSpeed(MeanWind):
    def __init__(self, ws, shear=None):
        self.ws = ws
        assert isinstance(shear, PyWakeShear) or shear is None, "Shear must be PyWake shear or None"
        self.shear = shear

    def __call__(self, xyz, uvw):
        U = self.ws
        if isinstance(self.shear, PyWakeShear):
            class LocalWind():
                coords = {}
            U = self.shear(localWind=LocalWind(), WS_ilk=U, h=np.maximum(xyz[2], 0))[:, 0, 0]
        uvw[0] += U
        return uvw
