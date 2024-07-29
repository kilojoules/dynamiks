import matplotlib.pyplot as plt
import numpy as np
from dynamiks.views import Points


class Flow():
    def __init__(self, uvw='u', include_wakes=True):
        if len(uvw) == 1:
            self.comp = 'uvw'.index(uvw)
        else:
            self.comp = ['uvw'.index(uvw) for uvw in uvw]
        self.include_wakes = include_wakes

    def __call__(self, flowSimulation, view):
        flow = flowSimulation.get_windspeed(view, include_wakes=self.include_wakes)[self.comp]
        if isinstance(self.comp, int):
            return flow
        else:
            return np.sqrt(np.sum(flow**2, 0))


class Flow2DVisualizer():
    def __init__(self, flow2d=Flow(), levels=55, color_bar=True, view=None):
        self.levels = levels
        self.color_bar = color_bar
        self.flow2d = flow2d
        if view:
            self.initialize(view)
        self.value_lim = [1e100, -1e100]

    def initialize(self, view):
        self.view = view

    def __call__(self, flowSimulation):
        flow = self.flow2d(flowSimulation, self.view).T
        if isinstance(self.levels, int):
            self.value_lim = [np.floor(np.minimum(self.value_lim[0], flow.min())),
                              np.ceil(np.maximum(self.value_lim[1], flow.max()))]
            levels = np.linspace(*self.value_lim, self.levels)
        else:
            levels = self.levels

        X, Y = self.view.XY(flowSimulation.wind_direction, flowSimulation.center_offset)
        c = self.view.ax.contourf(X, Y, flow, levels=levels)
        if self.color_bar and not hasattr(self, 'cb'):
            self.cb = plt.colorbar(c)


class Flow1DVisualizer(Flow2DVisualizer):
    def __init__(self, flow=Flow(), view=None):
        self.initialize(view)
        self.flow = flow

    def __call__(self, flowSimulation):
        flow = self.flow(flowSimulation, self.view)
        if self.view.plane[0] == 'z':
            self.view.ax.plot(flow, self.view.X)
        else:
            self.view.ax.plot(self.view.X, flow)


class MPIDummyFlowVisualizer(Flow2DVisualizer):
    def __call__(self, flowSimulation):  # pragma: no cover
        self.flow2d(flowSimulation, Points(x=[], y=[], z=[]))
