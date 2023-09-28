import matplotlib.pyplot as plt
from py_wake.wind_turbines import WindTurbines as WindTurbinesPW
from abc import ABC, abstractmethod


class WindTurbines(ABC):
    def __init__(self, names):
        self._names = names
        self.step_handlers = []

    @abstractmethod
    def diameter(self, idx=slice(None)):
        ""

    @abstractmethod
    def hub_height(self, idx=slice(None)):
        ""

    def rotor_avg_windspeed(self, include_wakes, idx=slice(None)):
        x, y, z = self.rotor_position[:, idx]
        uvw = self.flowSimulation.get_windspeed(x, y, z, include_wakes=False)
        if include_wakes:
            # subtract deficit from all other wind turbines
            deficits_i = self.flowSimulation._get_deficits_xi(x, y, z)
            deficits_i[idx] = 0
            uvw[0] -= deficits_i.sum(0)
        return uvw

    @abstractmethod
    def rotor_avg_ti(self, idx=slice(None)):
        ""

    @abstractmethod
    def ct(self, idx=slice(None)):
        ""

    def power(self, idx, include_wakes=True):
        ""

    def rotor_avg_induction(self, idx):
        ""

    @abstractmethod
    def axisymetric_induction(self, idx=slice(None)):
        ""

    def plot_xy(self, ax=None):
        ax = ax or plt.gca()
        x, y = self.position[:2]
        WindTurbinesPW.plot_xy(self, x, y, types=self.types, wd=270, ax=ax)

    def plot_xz(self, ax=None):
        ax = ax or plt.gca()
        x, _, z = self.position
        WindTurbinesPW.plot_yz(self, x, z, types=self.types, wd=180, ax=ax)

    def plot_yz(self, ax=None):
        ax = ax or plt.gca()
        _, y, z = self.position
        WindTurbinesPW.plot_yz(self, y, z, types=self.types, wd=270, ax=ax)
