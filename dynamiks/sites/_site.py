from abc import ABC
import numpy as np
from numpy import newaxis as na
from dynamiks.views import Grid3D, Points
from py_wake.site.shear import Shear as PyWakeShear


class Site(ABC):
    ""


class TurbulenceFieldSite(Site):
    def __init__(self, ws, ti, turbulenceField, shear=None):
        self.ws = ws
        self.ti = ti
        self.turbulenceField = turbulenceField
        assert isinstance(shear, PyWakeShear) or shear is None, "Shear must be PyWake shear or None"
        self.shear = shear
        self.time = 0
        self.step_handlers = [self.step]

    def get_windspeed(self, x, y, z, time=None):
        return self.get_windspeed_grid(Points(x, y, z), time)

    def add_mean_wind(self, xyz, uvw):
        U = self.ws
        if isinstance(self.shear, PyWakeShear):
            class LocalWind():
                coords = {}
            U = self.shear(localWind=LocalWind(), WS_ilk=U, h=np.maximum(xyz[2], 0))[:, 0, 0]
        uvw[0] += U
        return uvw

    def get_windspeed_grid(self, grid, time=None):
        if time is None:
            time = self.time
        if (isinstance(grid, Grid3D) or grid.adaptive) and hasattr(self.turbulenceField, 'get_axes'):
            def slice_repeat(s, N):
                if isinstance(s, np.ndarray):
                    s = s % N
                return s

            if isinstance(grid, Grid3D):
                slices = grid.slices
            else:
                slices = grid.get_slices(*self.turbulenceField.get_axes(time))
            shape = self.turbulenceField.uvw.shape[1:]
            x_slice, y_slice, z_slice = [slice_repeat(s, N) for s, N in zip(slices, shape)]
            xyz = np.meshgrid(grid.x, grid.y, grid.z, indexing='ij')
            uvw = self.turbulenceField.uvw[:, x_slice][:, :, y_slice][:, :, :, z_slice].copy()
        elif isinstance(grid, Points):
            xyz = grid.x, grid.y, grid.z
            uvw = self.turbulenceField(grid.x, grid.y, grid.z, time)
        else:
            x, y, z = grid.x, grid.y, grid.z
            if any([v is None for v in [x, y, z]]):
                adap_err = ["", "or set adaptive to True "][hasattr(self.turbulenceField, 'x')]
                err = f'Grid undefined. Please specify the grid explicitly {adap_err}when instantiating {grid.__class__.__name__}'
                raise TypeError(err)

            xyz = X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
            uvw = self.turbulenceField(X.ravel(), Y.ravel(), Z.ravel(), time=time).reshape((3,) + X.shape)

        return self.add_mean_wind(xyz, uvw)

    def get_turbulence_intensity(self, x, y, z):
        return self.get_windspeed(x, y, z)[0] * 0 + self.ti

    def step(self, flowSimulation):
        self.time = flowSimulation.time
