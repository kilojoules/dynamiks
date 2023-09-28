import matplotlib.pyplot as plt


class Flow():
    def __init__(self, uvw='u', include_wakes=True):
        self.comp = 'uvw'.index(uvw)
        self.include_wakes = include_wakes

    def __call__(self, flowSimulation, view):
        return flowSimulation.get_windspeed_grid(view, self.include_wakes)[self.comp].squeeze()


class Flow2DVisualizer():
    def __init__(self, view, flow2d=Flow(), ax=None, levels=50, color_bar=True):

        self.ax = ax or plt.gca()
        self.levels = levels
        self.color_bar = color_bar
        self.view = view
        self.flow2d = flow2d

    def __call__(self, flowSimulation):
        flow = self.flow2d(flowSimulation, self.view).T
        X, Y = self.view.XY
        c = self.ax.contourf(X, Y, flow, levels=self.levels)
        if self.color_bar:
            if hasattr(self, 'cb'):
                self.cb.remove()
            self.cb = plt.colorbar(c)


class Flow1DVisualizer():
    def __init__(self, grid, flow=Flow(), ax=None):
        self.ax = ax or plt.gca()
        self.view = grid
        self.flow = flow

    def __call__(self, flowSimulation):
        flow = self.flow(flowSimulation, self.view)
        self.ax.plot(self.view.X, flow)
