import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
import os
from tqdm.auto import tqdm
from dynamiks.views import EastNorthView
from dynamiks.utils.geometry import get_east_north_height
from multiclass_interface import mpi_interface


# [plt.plot([])[0].get_color() for _ in range(10)]
color_lst = [
    '#1f77b4',
    '#ff7f0e',
    '#2ca02c',
    '#d62728',
    '#9467bd',
    '#8c564b',
    '#e377c2',
    '#7f7f7f',
    '#bcbd22',
    '#17becf']


class AnimationFigure():
    def __init__(self, fig=None, **fig_kw):
        plt.ioff()
        self.fig = fig or plt.figure(**fig_kw)
        self.gca = self.fig.gca
        self.subplots = self.fig.subplots
        self.clf = self.fig.clf

    def animate(self, flowSimulation, frames=100, dt=1, interval=10, repeat=False, verbose=True):
        pbar = tqdm(total=frames, disable=not (verbose and mpi_interface.main))
        time_start = flowSimulation.time

        def step(index):
            if pbar.n <= index:
                pbar.update()
            if index == 0:
                for step_handler in flowSimulation.step_handlers:
                    step_handler(flowSimulation)
            flowSimulation.run(time_start + dt * index)

        self.animation = FuncAnimation(self.fig, step, frames=frames,
                                       interval=interval, blit=False, repeat=repeat)
        self.interval = interval
        return self.animation

    def __call__(self, fs):
        ""

    def save(self, filename):
        ext = os.path.splitext(filename)[1].lower()
        if ext == '.gif':
            writergif = PillowWriter(fps=1000 / self.interval)
            self.animation.save(filename, writer=writergif)
        else:
            self.animation.save(filename, fps=1000 / self.interval, dpi=300)

    def show(self):
        plt.show()  # pragma: no cover


class InteractiveFigure():
    def __init__(self, fig=None, **fig_kw):
        plt.ion()
        self.fig = fig or plt.figure(**fig_kw)
        self.gca = self.fig.gca
        self.subplots = self.fig.subplots
        self.clf = self.fig.clf

    def __call__(self, flowSimulation):
        update_figure(self.fig)


def update_figure(fig):
    try:  # pragma: no cover
        from IPython import get_ipython
        assert 'IPKernelApp' in get_ipython().config
        from IPython import display
        display.display(fig)
        display.clear_output(wait=True)
    except (ModuleNotFoundError, AttributeError, AssertionError):
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.show()


class AxesInitializer():
    def __init__(self, ax, xlabel=None, ylabel=None, title=None, xlim=None, ylim=None, axis='auto'):
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.title = title
        # if ax is None:
        #     ax = plt.figure().gca()
        self.ax = ax
        self.xlim = xlim
        self.ylim = ylim
        self.set_lim()
        self.axis = axis

    def set_lim(self):
        if self.xlim is not None and self.xlim is not False:
            self.ax.set_xlim(self.xlim)
        if self.ylim is not None and self.ylim is not False:
            self.ax.set_ylim(self.ylim)

    def __call__(self, fs):
        # try:  # pragma: no cover
        #     from IPython import get_ipython
        #     # assert 'IPKernelApp' in get_ipython().config
        #     # from IPython import display
        #     # display.clear_output(wait=True)
        #     # display.display(self.ax.figure)
        # except (ModuleNotFoundError, AttributeError, AssertionError):
        #     pass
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


class ParticleVisualizer():
    def __init__(self, deficit_profile=False, velocity=False, view=None):
        self.deficit_profile = deficit_profile
        self.velocity = velocity
        if view:
            self.initialize(view)

    def initialize(self, view):
        self.xy_index = ['xyz'.index(c) for c in view.plane]
        self.view = view

    def __call__(self, flowSimulation):

        fs = flowSimulation

        # index of first, x, and second, y, axis
        ax = self.view.ax
        for i in range(fs.n_wt):
            c = color_lst[i % len(color_lst)]
            xy = fs.particle_position_xip[self.xy_index, i]
            if isinstance(self.view, EastNorthView):
                xy = get_east_north_height([xy[0], xy[1], xy[0] * 0], fs.wind_direction, fs.center_offset)[:2]

            x, y = xy[:, np.argsort(xy[0])]

            style = ['.-', '.'][self.velocity]

            ax.plot(x, y, style, color=c)

            if self.deficit_profile:
                for j, (x, y) in enumerate(xy.T):
                    # TODO: 5x max(R)???
                    assert self.view.plane == 'xy', f'requested plane {self.view.plane} and only xy is implemented'
                    hcw = np.linspace(-5 * 40, 5 * 40)
                    deficit = fs.windTurbinesParticles[i].particles[0][j].get_profile(x, hcw, 0)

                    ax.plot(x + deficit * 10, y + hcw, color=c)

            if self.velocity:
                u, v = fs.particle_velocity_uip[self.xy_index, i]
                if isinstance(self.view, EastNorthView):
                    u, v = get_east_north_height([u, v, u * 0], fs.wind_direction, np.array([0, 0, 0]))[:2]
                ax.quiver(*xy, u, v, color=c)
