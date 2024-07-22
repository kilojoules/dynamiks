import inspect

import matplotlib.pyplot as plt
import numpy as np
from py_wake.wind_turbines._wind_turbines import WindTurbines as WindTurbinesPW
from py_wake.deficit_models.utils import ct2a_madsen
from dynamiks.wind_turbines.axisymetric_induction import InductionMatch

from dynamiks.wind_turbines._windTurbines import WindTurbines
from numpy import newaxis as na
from multiclass_interface.multiprocess_interface import MultiProcessClassInterface
import atexit
from dynamiks.views import EastNorthView


class PyWakeWindTurbines(WindTurbines):
    def __init__(self, x, y, windTurbine, types=0, z=0, inductionModel=None):
        if isinstance(windTurbine, (list, tuple)):
            windTurbine = WindTurbinesPW.from_WindTurbine_lst(windTurbine)

        WindTurbines.__init__(self, windTurbine._names, x, y, z)
        assert isinstance(windTurbine, WindTurbinesPW)

        self.rotor_positions_east_north = self.positions_east_north.copy()
        self.rotor_positions_east_north[2] += windTurbine.hub_height(types)

        self.inductionModel = inductionModel or InductionMatch()
        self.windTurbine = windTurbine
        self.types = np.zeros(len(x), dtype=int) + types
        self._yaw = np.zeros(len(x))
        self._tilt = np.zeros(len(x))
        self.add_sensor('wind_speed', lambda wt: self.rotor_avg_windspeed(include_wakes=True)[0])
        self.add_sensor('freestream_wind_speed', lambda wt: self.rotor_avg_windspeed(include_wakes=False)[0])
        self.add_sensor('power', lambda wt: wt.power())
        self.add_sensor('ct', lambda wt: wt.ct())
        self.add_sensor('yaw', (lambda wt: wt.yaw), (lambda wt, value: wt.__class__.yaw.fset(wt, value)))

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
            def rotor_positions_east_north(self):
                return self.windTurbines.rotor_positions_east_north[:, idx]

            def __getattr__(self, name):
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

    def ct(self, ws=None, idx=slice(None)):
        options = {'type': self.types[idx], 'yaw': self.yaw[idx], 'tilt': self.tilt[idx]}
        r, o = self.windTurbine.powerCtFunction.required_inputs, self.windTurbine.powerCtFunction.optional_inputs
        kwargs = {k: options[k] for k in set(r) | (set(o) & set(options))}

        if ws is None:
            ws = self.rotor_avg_windspeed(include_wakes=True, idx=idx)[0]
        return self.windTurbine.ct(ws, **kwargs)

    def power(self, include_wakes=True, idx=slice(None)):
        options = {'type': self.types[idx], 'yaw': self.yaw[idx], 'tilt': self.tilt[idx]}
        r, o = self.windTurbine.powerCtFunction.required_inputs, self.windTurbine.powerCtFunction.optional_inputs
        kwargs = {k: options[k] for k in set(r) | (set(o) & set(options))}
        return self.windTurbine.power(self.rotor_avg_windspeed(idx=idx, include_wakes=include_wakes)[0], **kwargs)

    def rotor_avg_induction(self, idx=slice(None)):
        return ct2a_madsen(self.ct(idx=idx))

    def axisymetric_induction(self, r, idx=slice(None)):
        tsr = 7
        a_target_lst = self.rotor_avg_induction(idx)
        a = np.moveaxis([self.inductionModel(tsr=tsr, a_target=a_target, r=r)[1]
                         for a_target in np.atleast_1d(a_target_lst)], 0, -1)
        if isinstance(idx, int):
            a = a[..., 0]
        return a

    def yaw_tilt(self, idx=slice(None)):
        return np.array([self.yaw[idx], self.tilt[idx]])

    def plot_windTurbines(self, flowSimulation, view):
        yaw, tilt = self.yaw_tilt()

        if isinstance(view, EastNorthView):
            x, y = self.positions_east_north[:2]
            f, wd = WindTurbinesPW.plot_xy, flowSimulation.wind_direction
        else:
            xi, yi = ['xyz'.index(v) for v in view.plane]
            x, y = self.positions_xyz[[xi, yi]]

            f, wd = {'xy': (WindTurbinesPW.plot_xy, 270),
                     'xz': (WindTurbinesPW.plot_yz, 180),
                     'yz': (WindTurbinesPW.plot_yz, 270)}[view.plane]
        f(self, x, y, types=self.types, wd=wd, yaw=yaw, tilt=tilt, ax=view.ax)


class DummyWT():
    def __init__(self, x, y):
        self.x = x
        self.y = y


class ParallelPyWakeWindTurbines(PyWakeWindTurbines):
    def __init__(self, x, y, windTurbine, types=0, z=0, inductionModel=None):
        PyWakeWindTurbines.__init__(self, x, y, windTurbine, types=types, z=z, inductionModel=inductionModel)
        self.dist_wt = MultiProcessClassInterface(DummyWT, [(x, y) for x, y in zip(x, y)])
        atexit.register(self.dist_wt.close)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.dist_wt.close()
