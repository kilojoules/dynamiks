import matplotlib.pyplot as plt
from py_wake.wind_turbines import WindTurbines as WindTurbinesPW
from abc import ABC, abstractmethod
import numpy as np


class WindTurbines(ABC):
    def __init__(self, names, N):
        self.N = N
        self._names = names
        self.step_handlers = []

    @abstractmethod
    def diameter(self, idx=slice(None)):
        ""

    @abstractmethod
    def hub_height(self, idx=slice(None)):
        ""

    def rotor_avg_windspeed(self, include_wakes, idx=slice(None)):
        if not isinstance(idx, (int, np.integer)):
            return np.array([WindTurbines.rotor_avg_windspeed(self, include_wakes, i)
                            for i in np.arange(self.N)[idx]]).T

        x, y, z = self.rotor_position[:, idx]
        # x,y,z is floats (not arrays) but get_windspeed returns a list, so extract for first position
        return self.flowSimulation.get_windspeed(x, y, z, include_wakes=include_wakes, exclude_wake_from=[idx])[:, 0]

    def rotor_avg_ti(self, idx=slice(None)):
        # TODO: Change to effective TI instead of ambient???
        x, y, z = self.rotor_position[:, idx]
        return self.flowSimulation.get_turbulence_intensity(x, y, z, False)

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

    @abstractmethod
    def yaw_tilt(self):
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
