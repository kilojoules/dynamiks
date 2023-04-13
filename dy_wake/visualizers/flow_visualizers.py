import matplotlib.pyplot as plt
from dy_wake.visualizers.visualizer_utils import StepVisualizer


class Flow():
    def __init__(self, uvw='u', include_wakes=True):
        self.comp = 'uvw'.index(uvw)
        self.include_wakes = include_wakes

    def __call__(self, flowSimulation, grid):
        return flowSimulation.get_windspeed_grid(grid, self.include_wakes)[self.comp].squeeze()


class Flow2DVisualizer(StepVisualizer):
    def __init__(self, grid, flow2d=Flow(), ax=None, levels=50, color_bar=True, dt=None):
        StepVisualizer.__init__(self, dt)
        self.ax = ax or plt.gca()
        self.levels = levels
        self.color_bar = color_bar
        self.grid = grid
        self.flow2d = flow2d

    def _plot(self, flowSimulation):
        flow = self.flow2d(flowSimulation, self.grid).T
        X, Y = self.grid.XY
        c = self.ax.contourf(X, Y, flow, levels=self.levels)
        if self.color_bar:
            if hasattr(self, 'cb'):
                self.cb.remove()
            self.cb = plt.colorbar(c)


class Flow1DVisualizer(StepVisualizer):
    def __init__(self, grid, flow=Flow(), ax=None, dt=None):
        StepVisualizer.__init__(self, dt)
        self.ax = ax or plt.gca()
        self.grid = grid
        self.flow = flow

    def _plot(self, flowSimulation):
        flow = self.flow(flowSimulation, self.grid)
        self.ax.plot(self.grid.X, flow)
