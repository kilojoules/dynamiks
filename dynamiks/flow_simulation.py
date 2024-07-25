from numpy import newaxis as na
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from dynamiks.views import XYView, View2D, View1D
from dynamiks.visualizers.flow_visualizers import Flow2DVisualizer, Flow1DVisualizer, MPIDummyFlowVisualizer
from dynamiks.visualizers.visualizer_utils import InteractiveFigure, AxesInitializer, AnimationFigure, ParticleVisualizer
import numpy as np
import xarray as xr
import time
from dynamiks.utils.geometry import get_east_north_height, get_xyz
from multiclass_interface import mpi_interface
from abc import ABC, abstractmethod
from multiclass_interface import mpi_interface


"""
suffixes:
u: uvw component
x: xyz component
i: wt
g: 1,2 or 3 grid dimensions
"""
step_handler_time = {}


class FlowSimulation(ABC):

    def __init__(self, site, windTurbines, dt, wind_direction=270, step_handlers=None):

        self.site = site
        site.initialize(self)
        self.step_handlers = step_handlers or []

        self._wind_direction = wind_direction
        wt_pos = windTurbines.positions_east_north
        self.center_offset = (wt_pos.max(1) + wt_pos.min(1)) / 2
        windTurbines.initialize(self)
        self.n_wt = windTurbines.N
        self.windTurbines = windTurbines
        self.step_handlers = site.step_handlers + windTurbines.step_handlers + self.step_handlers

        self.dt = float(dt)
        self.time = 0
        self.n_wt = self.windTurbines.N
        # self.wt_diameters = self.windTurbines.diameter()

    @property
    def wind_direction(self):
        return self._wind_direction

    @wind_direction.setter
    def wind_direction(self, wd):
        p_pos_eip = get_east_north_height(self.particle_position_xip, self.wind_direction, self.center_offset)
        p_vel_eip = get_east_north_height(self.particle_velocity_uip, self.wind_direction, np.array([0, 0, 0]))
        self._wind_direction = wd
        self.particle_position_xip = get_xyz(p_pos_eip, self.wind_direction, self.center_offset)
        self.particle_velocity_uip = get_xyz(p_vel_eip, self.wind_direction, np.array([0, 0, 0]))

    def run(self, time_stop, verbose=False):
        steps = int(np.ceil(np.round((time_stop - self.time) / self.dt, 6)))
        for _ in tqdm(range(steps), disable=not (verbose and mpi_interface.main)):
            self.step()

    def step(self):
        self.time = np.round(self.time + self.dt, 6)
        self.step_stephandlers()

    def step_stephandlers(self):
        for step_handler in self.step_handlers:

            if isinstance(step_handler, tuple):
                (t0, dt), step_handler = step_handler
                if self.time > t0 and np.round(self.time / dt, 6) % 1 == 0:
                    for sh in np.atleast_1d(step_handler):
                        sh(self)
            else:
                if hasattr(self, 'step_handler_time'):
                    t = time.time()
                    step_handler(self)
                    self.step_handler_time[step_handler] = time.time() - t + self.step_handler_time.get(step_handler, 0)
                else:
                    step_handler(self)

    def add_step_handlers(self, step_handlers, t0, dt=None):
        self.step_handlers.append(((t0, dt or self.dt), step_handlers))

    @abstractmethod
    def get_windspeed(self, xyz, include_wakes=True, time=None, xarray=False):
        """"""

    def _visualization_step_handlers(self, view,
                                     flowVisualizer,
                                     particleVisualizer):
        if not mpi_interface.main:  # pragma: no cover
            return [MPIDummyFlowVisualizer()]
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())

        ax_init = AxesInitializer(**view.get_ax_init_kwargs())

        if flowVisualizer is None:
            if isinstance(view, View1D):
                flowVisualizer = Flow1DVisualizer()
            elif isinstance(view, View2D):
                flowVisualizer = Flow2DVisualizer()
            else:
                raise ValueError(
                    f"Default FlowVisualizer does not support the view {view.__class__.__name__}. Please specify the desired FlowVisualizer")

        from dynamiks.dwm.dwm_flow_simulation import DWMFlowSimulation
        if particleVisualizer is None and isinstance(view, View2D) and isinstance(self, DWMFlowSimulation):
            particleVisualizer = ParticleVisualizer()

        flowVisualizer.initialize(view)

        step_handlers = [ax_init, flowVisualizer,
                         view.get_plot_windTurbines()]
        if particleVisualizer:
            particleVisualizer.initialize(view)
            step_handlers.append(particleVisualizer)

        def set_axis_lim(fs):
            ax_init.ax.axis(ax_init.axis)
            ax_init.set_lim()
        step_handlers.append(set_axis_lim)

        return step_handlers

    def visualize(self, time_stop, dt=None, view=None,
                  flowVisualizer=None,
                  particleVisualizer=None,
                  id=""):
        assert isinstance(dt, (int, float, type(None))), f"dt must be int, float or None, but is {dt}"
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())

        with plt.ion():
            if view and view.ax:
                fig = InteractiveFigure(view.ax.figure)

            step_handlers = self._visualization_step_handlers(view=view, flowVisualizer=flowVisualizer,
                                                              particleVisualizer=particleVisualizer)
            step_handlers.append(fig)
            if dt is not None:
                step_handlers = [((0, dt), step_handlers)]
            self.step_handlers += step_handlers
            try:
                self.run(time_stop)
            finally:
                for sh in step_handlers:
                    self.step_handlers.remove(sh)

        return fig

    def show(self, view=None, flowVisualizer=None, particleVisualizer=None, show=True):

        step_handlers = self._visualization_step_handlers(view=view, flowVisualizer=flowVisualizer,
                                                          particleVisualizer=particleVisualizer)
        for step_handler in step_handlers:
            step_handler(self)
        if show:  # pragma: no cover
            plt.show()

    def animate(self, time_stop, filename=None, dt=None, interval=None,
                view=None, flowVisualizer=None, particleVisualizer=None, verbose=True):
        """
        Parameters
        ----------
        dt : float or None, optional
            Time step [s] between capturing frames from the simulation.
            If None, default, the time step of the flow simulation is used
        interval : float or None, optional
            Time step [ms] between frames in animation. If None, default, interval is set to 1000*dt, i.e. real time.
            Use shorter interval to speed up animation and longer interval to make slow motion
        """
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())

        with plt.ioff():
            if view and view.ax:
                fig = AnimationFigure(view.ax.figure)

        step_handlers = self._visualization_step_handlers(view=view, flowVisualizer=flowVisualizer,
                                                          particleVisualizer=particleVisualizer)
        dt = dt or self.dt
        time_steps = int(np.ceil((time_stop - self.time) / dt))
        self.step_handlers += step_handlers
        try:
            fig.animation = fig.animate(self, frames=time_steps, dt=dt, interval=interval or dt * 1000,
                                        repeat=False, verbose=verbose)
            if filename:
                fig.save(filename)
            else:  # pragma: no cover
                try:
                    from IPython import get_ipython
                    assert 'IPKernelApp' in get_ipython().config
                    fig = fig.animation.to_jshtml()
                except (ModuleNotFoundError, AttributeError, AssertionError):
                    fig.show()
        finally:
            for sh in step_handlers:
                self.step_handlers.remove(sh)
        return fig
