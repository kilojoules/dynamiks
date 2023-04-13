import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import figure
from matplotlib.animation import FuncAnimation, PillowWriter
import os
from abc import abstractmethod, ABC


class Figure():
    def __init__(self, **fig_kw):
        self.fig_kw = fig_kw

    @property
    def figure(self):
        if not hasattr(self, '_figure'):
            self._figure = plt.figure(**self.fig_kw)
        return self._figure

    @property
    def axes(self):
        return self.figure.axes

    def __getattr__(self, name):
        try:
            return object.__getattr__(self, name)
        except AttributeError:
            if name == '_figure':
                raise
            return getattr(self.figure, name)

    def subplots(self, nrows=1, ncols=1, **fig_kw):
        if hasattr(self, '_figure'):
            plt.close(self._figure)
        self._figure, axes = plt.subplots(nrows=nrows, ncols=ncols, **fig_kw)
        return self._figure, axes


class StepVisualizer(ABC):
    def __init__(self, dt):
        self.dt = dt or 0
        self.last_time = -9999

    def __call__(self, flowSimulation):
        if flowSimulation.time >= self.last_time + self.dt:
            self._plot(flowSimulation)
            self.last_time = flowSimulation.time

    @abstractmethod
    def _plot(self):
        ""


class AnimationFigure(Figure, StepVisualizer):
    def __init__(self, dt=None, axis='auto', **fig_kw):
        self.dt = dt
        plt.ioff()
        Figure.__init__(self, **fig_kw)
        StepVisualizer.__init__(self, dt)
        self.axis = axis

    def animate(self, flowSimulation, frames=100, interval=10, repeat=False):
        self.animation = FuncAnimation(self.figure, flowSimulation.step, frames=frames,
                                       interval=interval, blit=False, repeat=repeat)
        return self.animation

    def _plot(self, fs):
        ""

    def save(self, filename):
        ext = os.path.splitext(filename)[1].lower()
        if ext == '.gif':
            writergif = PillowWriter()
            self.animation.save(filename, writer=writergif)
        else:
            raise NotImplementedError()

    def show(self):
        plt.show()  # pragma: no cover


class InteractiveFigure(Figure, StepVisualizer):
    def __init__(self, dt=None, **fig_kw):
        self.dt = dt
        plt.ion()
        Figure.__init__(self, **fig_kw)
        StepVisualizer.__init__(self, dt)

    def _plot(self, flowSimulation):
        for ax in self.axes:
            if ax.get_xlim() == ax.get_ylim() == (-0.05500000000000001, 0.05500000000000001):
                ax.axis('scaled')

        self.figure.canvas.draw()
        self.figure.canvas.flush_events()


class AxesInitializer(StepVisualizer):
    def __init__(self, ax=None, xlabel=None, ylabel=None, title=None, xlim=None, ylim=None, axis='auto', dt=None):
        StepVisualizer.__init__(self, dt)
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.title = title
        if ax is None:
            ax = plt.gca()
        self.ax = ax
        self.xlim = xlim
        self.ylim = ylim
        self.set_lim()
        self.axis = axis

    def set_lim(self):
        if self.xlim is not None:
            self.ax.set_xlim(self.xlim)
        if self.ylim is not None:
            self.ax.set_ylim(self.ylim)

    def _plot(self, fs):
        self.ax.cla()
        if self.xlabel:
            self.ax.set_xlabel(self.xlabel)
        if self.ylabel:
            self.ax.set_ylabel(self.ylabel)
        if self.title:
            self.ax.set_title(self.title)
        else:
            self.ax.set_title(np.round(fs.time, 3))
        self.ax.axis(self.axis)
        self.set_lim()


class ParticleProfileVisualizer(StepVisualizer):
    def __init__(self, ax, dt=None):
        StepVisualizer.__init__(self, dt)
        self.colors = [plt.plot([])[0].get_color() for _ in range(10)]
        self.ax = ax

    def _plot(self, flowSimulation):

        fs = flowSimulation

        for i, c in enumerate(self.colors[:fs.n_wt]):
            xyz = fs.particle_positions_xyz[:, i]

            for j, (x, y, z) in enumerate(xyz.T):
                hcw = np.linspace(-5 * 40, 5 * 40)
                deficit = fs.particle_profiles[i, j].get_profile(hcw, 0)
                self.ax.plot(x + deficit * 10, y + hcw, color=c)

            x, y, z = xyz[:, np.argsort(xyz[0])]

            self.ax.plot(x, y, '.-', color=c)
