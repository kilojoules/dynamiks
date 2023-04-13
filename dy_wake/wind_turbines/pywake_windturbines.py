import inspect

import matplotlib.pyplot as plt
import numpy as np
from py_wake.wind_turbines._wind_turbines import WindTurbines
from dy_wake.wind_turbines.axisymetric_induction import InductionMatch
from py_wake.deficit_models.utils import ct2a_madsen


class PyWakeWindTurbines():
    def __init__(self, x, y, windTurbine, type=0, z=0, inductionModel=None):
        assert len(x) == len(y)
        assert isinstance(windTurbine, WindTurbines)
        z = np.zeros_like(x) + z

        self.position = np.array([x, y, z + windTurbine.hub_height(type)])

        self.inductionModel = inductionModel or InductionMatch()
        self.windTurbine = windTurbine
        self.type = np.zeros(len(x), dtype=int) + type

    def __getitem__(self, idx):
        class WindTurbine():
            def __init__(self, windTurbines, idx):
                self.windTurbines = windTurbines
                self.idx = idx

            @property
            def position(self):
                return self.windTurbines.position[:, idx]

            def __getattribute__(self, name):
                try:
                    return object.__getattribute__(self, name)
                except AttributeError:
                    attr = getattr(self.windTurbines, name)
                    if inspect.ismethod(attr) and 'idx' in inspect.getfullargspec(attr).args:
                        def wrap(*args, **kwargs):
                            return getattr(self.windTurbines, name)(*args, idx=self.idx, **kwargs)
                        return wrap
                    else:
                        return attr
        return WindTurbine(self, idx)

    def diameter(self, idx):
        return self.windTurbine.diameter(self.type[idx])

    def hub_height(self, idx):
        return self.windTurbine.hub_height(self.type[idx])

    def rotor_avg_windspeed(self, idx, include_wakes):
        x, y, z = self.position[:, idx]
        uvw = self.flowSimulation.get_windspeed(x, y, z, include_wakes=False)
        if include_wakes:
            deficits_i = self.flowSimulation._get_deficits_xi(x, y, z)
            deficits_i[idx] = 0
            uvw[0] -= deficits_i.sum(0)
        return uvw

    def rotor_avg_ti(self, idx):
        x, y, z = self.position[:, idx]
        return self.flowSimulation.get_turbulence_intensity(x, y, z, False)

    def ct(self, idx):
        options = {'type': self.type[idx]}
        kwargs = {k: options[k] for k in self.windTurbine.powerCtFunction.required_inputs}

        return self.windTurbine.ct(self.rotor_avg_windspeed(idx, include_wakes=True)[0], **kwargs)

    def power(self, idx, include_wakes=True):
        options = {'type': self.type[idx]}
        kwargs = {k: options[k] for k in self.windTurbine.powerCtFunction.required_inputs}

        return self.windTurbine.power(self.rotor_avg_windspeed(idx, include_wakes=include_wakes)[0], **kwargs)

    def rotor_avg_induction(self, idx):
        return ct2a_madsen(self.ct(idx))

    def axisymetric_induction(self, idx):
        tsr = 7
        a_target = self.rotor_avg_induction(idx)
        return self.inductionModel(tsr=tsr, a_target=a_target)

    def plot_xy(self, ax=None):
        ax = ax or plt.gca()
        x, y = self.position[:2]
        self.windTurbine.plot(x, y, wd=270, ax=ax)

    def plot_xz(self, ax=None):
        ax = ax or plt.gca()
        x, _, z = self.position
        self.windTurbine.plot_yz(x, z - self.hub_height(self.type), wd=180, ax=ax)

    def plot_yz(self, ax=None):
        ax = ax or plt.gca()
        _, y, z = self.position
        self.windTurbine.plot_yz(y, z - self.hub_height(self.type), wd=270, ax=ax)
