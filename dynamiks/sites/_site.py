from abc import ABC, abstractmethod
import numpy as np
from numpy import newaxis as na
from dynamiks.views import GridSlice3D, Points, Grid, View
from dynamiks.sites.mean_wind import ConstantWindSpeed
from dynamiks.sites.turbulence_fields import TurbulenceField, MannTurbulenceField


class Site(ABC):
    def __init__(self, ws):
        if isinstance(ws, (int, float)):
            ws = ConstantWindSpeed(ws)
        self.add_mean_windspeed = ws

        self.turbulence_transport_speed = self.add_mean_windspeed.ws
        self.step_handlers = [self.step]
        self.time = 0

    def initialize(self, flowSimulation):
        self.time = 0

    @abstractmethod
    def get_windspeed(self, view, time=None):
        ""

    def step(self, flowSimulation):
        self.time = flowSimulation.time


class UniformSite(Site):
    def __init__(self, ws, ti):
        """Uniform site without turbulence

        Parameters
        ----------
        ws : int, float or MeanWind-object
            mean wind speed or MeanWind-object, e.g. ConstantWindSpeed
        ti : int or float
            turbulence intensity (used as input to e.g. wake models with ti-dependent expansion factors or boundary conditions)
        """
        Site.__init__(self, ws)
        self.ti = ti
        self.turbulenceField = MannTurbulenceField(uvw=np.zeros((3, 0)), alphaepsilon=1, L=1, Gamma=1, Nxyz=(2, 2, 2),
                                                   dxyz=(1e6, 1e6, 1e6), double_xyz=(0, 0, 0))
        self.turbulence_offset = [-5e5, -5e5, 0]

    def get_windspeed(self, view, time=None):
        assert isinstance(view, View)
        if time is None:
            time = self.time
        if isinstance(view, Grid) and any([v is None for v in view]):
            err = f'Grid undefined. Please specify the grid explicitly when instantiating {view.__class__.__name__}'
            raise TypeError(err)

        xyz = view.XYZ
        uvw = np.array([*xyz], dtype=float) * 0
        return self.add_mean_windspeed(xyz, uvw, time)

    def get_turbulence_intensity(self, xyz):
        return xyz.x * 0 + self.ti


class TurbulenceFieldSite(Site):
    def __init__(self, ws, turbulenceField, turbulence_offset=[0, 0, 0], turbulence_transport_speed=None):
        """Site with mean wind and turbulence field

        Parameters
        ----------
        ws : int, float or MeanWind-object
            mean wind speed or MeanWind-object, e.g. ConstantWindSpeed
        turbulenceField : TurbulenceField
            E.g. MannTurbulenceField
        turbulence_offset : tuple(x,y,z), optional
            turbulence (x,y,z)-offset. Default is no offset
        turbulence_transport_speed : int, float or None, optional
            Turbulence field advection speed.
            If None (default), the speed is obtained from the mean wind speed
        """
        Site.__init__(self, ws)
        assert isinstance(turbulenceField, TurbulenceField)
        self.turbulence_offset = turbulence_offset
        self.turbulenceField = turbulenceField
        self.turbulence_transport_speed = turbulence_transport_speed or self.turbulence_transport_speed

    def initialize(self, flowSimulation):
        Site.initialize(self, flowSimulation)
        self.turbulenceField.initialize(flowSimulation)

    def get_windspeed(self, view):
        time = self.time
        assert isinstance(view, View)
        xyz = view.XYZ
        if isinstance(view, Points):
            uvw = self.turbulenceField(*xyz, time)
        elif (isinstance(view, GridSlice3D) or view.adaptive) and hasattr(self.turbulenceField, 'get_axes'):
            def slice_repeat(s, N):
                if isinstance(s, np.ndarray):
                    s = np.atleast_1d(s % N)
                return s

            if isinstance(view, GridSlice3D):
                slices = view.slices
            else:

                slices = view.get_slices(*self.turbulenceField.get_axes(time),
                                         mirror_xyz=self.turbulenceField.double_xyz)
            shape = self.turbulenceField.uvw.shape[1:]
            x_slice, y_slice, z_slice = [slice_repeat(s, N) for s, N in zip(slices, shape)]
            xyz = view.XYZ  # XYZ updated in view.get_slices
            s = (3,) + view.shape
            uvw = self.turbulenceField.uvw[:, x_slice][:, :, y_slice][:, :, :, z_slice].reshape(s).copy(order='F')
            uvw = uvw.astype(float)
        elif isinstance(view, Grid):
            if any([v is None for v in view]):
                adap_err = ["", "or set adaptive to True "][hasattr(self.turbulenceField, 'x')]
                err = f'Grid undefined. Please specify the grid explicitly {adap_err}when instantiating {view.__class__.__name__}'
                raise TypeError(err)
            uvw = self.turbulenceField(*xyz, time=time)
        else:  # pragma: no cover
            raise NotImplementedError(view.__class)
        return self.add_mean_windspeed(xyz, uvw, time)

    def get_turbulence_intensity(self, xyz):
        U = self.add_mean_windspeed(xyz, [0, 0, 0], self.time)[0]
        return xyz.x * 0 + self.turbulenceField.get_turbulence_intensity(xyz, U)
