import inspect

import matplotlib.pyplot as plt
import numpy as np
from py_wake.wind_turbines._wind_turbines import WindTurbines as WindTurbinesPW
from dynamiks.wind_turbines.axisymetric_induction import InductionMatch
from py_wake.deficit_models.utils import ct2a_madsen
from dynamiks.wind_turbines._windTurbines import WindTurbines
from numpy import newaxis as na


class PyWakeWindTurbines(WindTurbines):
    def __init__(self, x, y, windTurbine, types=0, z=0, inductionModel=None):
        assert len(x) == len(y)
        WindTurbines.__init__(self, windTurbine._names, N=len(x))
        assert isinstance(windTurbine, WindTurbinesPW)
        z = np.zeros_like(x) + z
        self.position = np.array([x, y, z])
        self.rotor_position = np.array([x, y, z + windTurbine.hub_height(types)])

        self.inductionModel = inductionModel or InductionMatch()
        self.windTurbine = windTurbine
        self.types = np.zeros(len(x), dtype=int) + types
        self._yaw = np.zeros(len(x))
        self._tilt = np.zeros(len(x))

    @property
    def yaw(self):
        return self._yaw

    @yaw.setter
    def yaw(self, yaw):
        self._yaw[:] = yaw

    @property
    def tilt(self):
        return self._tilt

    @tilt.setter
    def tilt(self, tilt):
        self._tilt[:] = tilt

    def __getitem__(self, idx):
        class WindTurbine():
            def __init__(self, windTurbines, idx):
                self.windTurbines = windTurbines
                self.idx = idx

            @property
            def rotor_position(self):
                return self.windTurbines.rotor_position[:, idx]

            def __getattribute__(self, name):
                try:
                    return object.__getattribute__(self, name)
                except AttributeError:
                    attr = getattr(self.windTurbines, name)
                    if inspect.ismethod(attr) and 'idx' in inspect.getfullargspec(attr).args:
                        def wrap(*args, **kwargs):
                            res = getattr(self.windTurbines, name)(*args, idx=self.idx, **kwargs)
                            if isinstance(self.idx, int):
                                res = res[..., na]
                            return res
                        return wrap
                    else:
                        return attr
        return WindTurbine(self, idx)

    def diameter(self, idx=slice(None)):
        return self.windTurbine.diameter(self.types[idx])

    def hub_height(self, idx=slice(None)):
        return self.windTurbine.hub_height(self.types[idx])

    def ct(self, idx=slice(None)):
        options = {'type': self.types[idx]}
        kwargs = {k: options[k] for k in self.windTurbine.powerCtFunction.required_inputs}

        return self.windTurbine.ct(self.rotor_avg_windspeed(include_wakes=True, idx=idx)[0], **kwargs)

    def power(self, idx=slice(None), include_wakes=True):
        options = {'type': self.types[idx]}
        kwargs = {k: options[k] for k in self.windTurbine.powerCtFunction.required_inputs}

        return self.windTurbine.power(self.rotor_avg_windspeed(idx=idx, include_wakes=include_wakes)[0], **kwargs)

    def rotor_avg_induction(self, idx=slice(None)):
        return ct2a_madsen(self.ct(idx))

    def axisymetric_induction(self, r, idx):
        tsr = 7
        a_target = self.rotor_avg_induction(idx)
        r, a = self.inductionModel(tsr=tsr, a_target=a_target, r=r)
        return a

    def yaw_tilt(self, idx=slice(None)):
        return np.array([self.yaw[idx], self.tilt[idx]])
