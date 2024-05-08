from numpy import newaxis as na
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from dynamiks.dwm.added_turbulence_models import SynchronizedAutoScalingIsotropicMannTurbulence

from dynamiks.views import XYView, Points, View, View2D, View1D
from dynamiks.visualizers.flow_visualizers import Flow2DVisualizer, Flow1DVisualizer
from dynamiks.visualizers.visualizer_utils import InteractiveFigure, AxesInitializer, AnimationFigure, ParticleVisualizer
import numpy as np
import xarray as xr
import time
from py_wake.utils.model_utils import check_model
from dynamiks.dwm.particle_motion_models import ParticleMotionModel
from py_wake.superposition_models import LinearSum
from dynamiks.dwm.particles_model import WindTurbinesParticles
from dynamiks.utils.geometry import get_east_north_height, get_xyz

"""
suffixes:
u: uvw component
x: xyz component
i: wt
g: 1,2 or 3 grid dimensions
p: particle
"""
step_handler_time = {}


class DWMFlowSimulation():
    """Dynamic wake meandering flow simulation.

    In this model, a row of particles are assosciated with each wind turbine.
    The particles holds information needed to calculate the deficit and added turbulence at down stream positions

    In each time step, all particles, except the first, are moved (meandered) with the wind (mostly downstream,
    but also in the crosswind and vertical direction.

    The first particle is fixed to the rotor center and updated with rotor position, wind speed, induction/ct etc.
    When the second particles has moved <d_particle> diameters downstream, the first particle is released, and
    the last particle is reset and fixed to the rotor center.


    """

    def __init__(self, site, windTurbines, particleDeficitGenerator, dt,
                 particleMotionModel=ParticleMotionModel(), d_particle=0.2, n_particles=None,
                 wind_direction=270,
                 step_handlers=None,
                 superpositionModel=LinearSum(),
                 addedTurbulenceModel=SynchronizedAutoScalingIsotropicMannTurbulence(),
                 windTurbinesParticles=WindTurbinesParticles
                 ):
        """
        Parameters
        ----------
        site : Site
            site object, e.g. dynamiks.sites.TurbulenceFieldSite
            see https://dynamiks.pages.windenergy.dtu.dk/dynamiks/notebooks/Site.html
        windTurbines : WindTurbines
            windTurbines object e.g. dynamiks.wind_turbines.PyWakeWindTurbines, dynamiks.wind_turbines.HAWC2WindTurbines
            see https://dynamiks.pages.windenergy.dtu.dk/dynamiks/notebooks/WindTurbines.html
        particleDeficitGenerator : ParticleDeficitGenerator
            Model to instantiate the wake deficit model of new particles, e.g.
            dynamiks.dwm.PyWakeDeficitGenerator, dynamiks.dwm.jDWMAinslieGenerator
            see https://dynamiks.pages.windenergy.dtu.dk/dynamiks/notebooks/DWMFlowSimulation.html#ParticleDeficitGenerator
        dt : float
            Time increment in dynamiks (sub models, e.g. HAWC2, are allowed to have smaller increments).
            Must be small enough to capture the interaction between flow model and wind turbines
        particleMotionModel : ParticleMotionModel, optional
            model to handle particles movement and velocity, e.g.
            dynamiks.particle_motion_models.ParticleMotionModel (default) or
            dynamiks.particle_motion_models.HillVortexParticleMotion
        d_particle : int or float, optional
            Distance between particles normalized with rotor diameter
            Default is 0.2D
            Must be small enough to capture non-linearities in wake and the particle meandering path
        n_particles : int or None
            Number of particles associated with each turbine.
            If None, default, the number of particles is set to cover 120% of the farm size (at least 10)
        wind_direction : int or float, optional
            Wind direction used internally to rotate the wind farm (x is always the turbulence box advection direction).
            Use the EastNorthView to see the wind from the right direction.
        step_handlers : list
            List of step handlers that is called in every time step.
            Step handlers can be:
            - step_handler, i.e. a function, f(flowSimulation)->None
            - (<time_start>, <time_step>, step_handler)
            - (<time_start>, <time_step>, [step_handler1, step_handler2, ...])
        superpositionModel : py_wake.SuperpositionModel, optional
            model used to sum up deficits from multiple wind turbines.
            Default model is LinearSum from py_wake.py_wake.superposition_models
        addedTurbulenceModel : AddedTurbulenceModel, optional
            AddedTurbulence model object
            Default is SynchronizedAutoScalingIsotropicMannTurbulence
        windTurbinesParticles : {WindTurbinesParticles, DistributedWindTurbinesParticles}, optional
            Default is WindTurbinesParticles
            Use DistributedWindTurbinesParticles to improve parallel performance
        """
        self.particleDeficitGenerator = particleDeficitGenerator
        self.superpositionModel = superpositionModel

        check_model(particleMotionModel, ParticleMotionModel, arg_name="particleMotionModel")
        self.particleMotionModel = particleMotionModel

        self.step_handlers = step_handlers or []
        self.site = site
        site.initialize(self)

        self._wind_direction = wind_direction
        wt_pos = windTurbines.positions_east_north
        self.center_offset = (wt_pos.max(1) + wt_pos.min(1)) / 2
        windTurbines.initialize(self)
        self.n_wt = windTurbines.N
        self.windTurbines = windTurbines

        self.step_handlers = site.step_handlers + windTurbines.step_handlers + self.step_handlers
        self.dt = float(dt)
        self.time = 0

        if addedTurbulenceModel:
            addedTurbulenceModel.initialize(self)
        self.n_wt = n_wt = self.windTurbines.N
        self.wt_diameters = D = self.windTurbines.diameter()

        self.d_particle = d_particle * D
        if n_particles is None:
            # farm size in downwind direction
            x = self.windTurbines.rotor_positions_xyz[0]
            farm_size = x.max() - x.min()
            n_particles = np.maximum(int(np.ceil(farm_size * 1.2 / min(self.d_particle))), 10)

        # assert np.all(self.d_particle * self.n_particles > farm_size)
        self.n_particles = n_particles
        self.particle_position_xip = (((np.arange(self.n_particles)[na] *
                                        self.d_particle[:, na])[na] *
                                       np.array([1., 0, 0])[:, na, na]) +
                                      self.windTurbines.rotor_positions_xyz[:, :, na])

        self.particleMotionModel.initialize(self)
        self._last_particle_index = np.full(n_wt, -1, dtype=int)
        self.boundary_particle_index = np.zeros(n_wt, dtype=int)
        self._active_particles = np.full((n_wt, self.n_particles), False, dtype=bool)

        self.windTurbinesParticles = windTurbinesParticles(
            windTurbines, n_particles, particleDeficitGenerator, addedTurbulenceModel)
        self.kwargs_func = self.particleDeficitGenerator.get_kwargs_func()

        for i in range(n_wt):
            kwargs = self.kwargs_func(self.windTurbines[i])
            self.windTurbinesParticles[i].reset_particle(0, self.particle_position_xip[:, i, 0], kwargs)

        self.particle_velocity_uip = self.particleMotionModel(self.particle_position_xip, None)[1]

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
        for _ in tqdm(range(steps), disable=not verbose):
            self.step()

    def step(self):
        self.time = np.round(self.time + self.dt, 6)

        windturbine_positions = self.windTurbines.positions_xyz
        rotor_positions = self.windTurbines.rotor_positions_xyz

        dx = (self.particle_position_xip[0, np.arange(self.n_wt), (self.boundary_particle_index + 1) % self.n_particles] -
              windturbine_positions[0])  # could also be rotor_position
        m = (dx >= self.d_particle)

        if any(m):

            # emit old boundary particle
            for i, p in enumerate(self.boundary_particle_index):
                if m[i]:
                    self.windTurbinesParticles[i].emit_particle(p, rotor_positions[:, i])

            # update boundary_particle_index
            self.boundary_particle_index[m] = (self.boundary_particle_index[m] - 1) % self.n_particles

            # reset new boundary particle
            for i, p in enumerate(self.boundary_particle_index):
                if m[i]:
                    kwargs = self.kwargs_func(self.windTurbines[i])
                    self.windTurbinesParticles[i].reset_particle(p, rotor_positions[:, i], kwargs)

                    # set new boundary particle speed
                    self.particle_position_xip[:, i, p] = rotor_positions[:, i]
                    self.particle_velocity_uip[:, i, p] = self.particleMotionModel(
                        rotor_positions[:, [i], na], None, [i])[1][:, 0, 0]

            self.particle_position_xip[:, m, self.boundary_particle_index[m]] = rotor_positions[:, m]

        # propagate active particles
        self.particle_position_xip, self.particle_velocity_uip = self.particleMotionModel(
            self.particle_position_xip, self.particle_velocity_uip)

        # reset boundary particle position to windTurbine rotor positions
        self.particle_position_xip[:,
                                   np.arange(self.n_wt),
                                   self.boundary_particle_index] = rotor_positions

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

    def get_windspeed(self, xyz, include_wakes, exclude_wake_from=[], time=None, xarray=False):
        if isinstance(xyz, (list, tuple, np.ndarray)):
            view = Points(*xyz)
        else:
            view = xyz
        uvw = self.site.get_windspeed(view, time)

        if include_wakes:
            deficit = self.get_deficit(view, exclude_wake_from)
            uvw -= deficit
        if xarray:
            return xr.DataArray(uvw, dims=['uvw'] + list(view.plane),
                                coords={'uvw': ['u', 'v', 'w'], **view.get_coords(self)},
                                attrs={xyz: getattr(view, xyz) for xyz in 'xyz' if xyz not in view.plane})
        else:
            return uvw

    def get_deficit(self, view, exclude_wake_from=[]):
        assert isinstance(view, View)
        x = view[0]
        src_wt_lst = np.array([i for i in np.arange(self.n_wt) if i not in exclude_wake_from])

        if len(src_wt_lst) == 0:
            return 0

        if len(np.unique(x)) == 1:
            x = float(np.unique(x)[0])

            # for each wt, find index of the particle before and after x
            px = self.particle_position_xip[0, src_wt_lst]
            # index of most downstream particle (particles downstream of x are set far upstream)
            i0 = np.argmax(px - (px > x) * 1e10, 1)
            i1 = np.argmin(px + (px < x) * 1e10, 1)

            # exclude wt if first particle is downstream of x or last particle is upstream of x
            i_ = np.arange(len(src_wt_lst))
            m = (px[i_, i0] <= x) & (px[i_, i1] >= x)
            if np.any(m):
                src_wt_lst = src_wt_lst[m]
                i0, i1 = i0[m], i1[m]
            else:
                return 0
            mask_ip = np.array([i0, i1]).T.tolist()
        elif isinstance(view, Points):
            deficit_up = np.zeros((3, len(x)))
            for x_ in np.unique(x):
                m = x_ == x
                deficit_up[:, m] = self.get_deficit(Points(*[view[i][m] for i in [0, 1, 2]]), exclude_wake_from)
            return deficit_up
        else:
            def get_mask(src_wt):
                px = self.particle_position_xip[0, src_wt]
                j = np.argsort(px)
                idx = np.searchsorted(px[j], x)
                low = np.minimum(np.maximum(np.unique(idx) - 1, 0), len(px) - 2)
                high = np.minimum(np.maximum(np.unique(idx), 1), len(px) - 1)
                idx = sorted(np.unique(np.r_[low, high]))
                return j[idx]
            mask_ip = [get_mask(src_wt) for src_wt in src_wt_lst]

        deficit_iug = self.windTurbinesParticles[src_wt_lst].get_deficit(
            view, [self.particle_position_xip[:, i] for i in src_wt_lst], mask_ip,
            self.time, self.windTurbines.rotor_positions_xyz[:, src_wt_lst].T.tolist())
        return self.superpositionModel(deficit_iug)

    def get_turbulence_intensity(self, xyz, include_wake_turbulence):
        if isinstance(xyz, (list, tuple, np.ndarray)):
            view = Points(*xyz)
        else:
            view = xyz
        return self.site.get_turbulence_intensity(view)

    def _visualization_step_handlers(self, view,
                                     flowVisualizer,
                                     particleVisualizer):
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

        if particleVisualizer is None and isinstance(view, View2D):
            particleVisualizer = ParticleVisualizer()

        flowVisualizer.initialize(view)

        step_handlers = [ax_init, flowVisualizer,
                         view.get_plot_windturbines()]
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

    def animate(self, time_stop, filename=None,
                view=None, flowVisualizer=None, particleVisualizer=None, verbose=True):
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())

        with plt.ioff():
            if view and view.ax:
                fig = AnimationFigure(view.ax.figure)

        step_handlers = self._visualization_step_handlers(view=view, flowVisualizer=flowVisualizer,
                                                          particleVisualizer=particleVisualizer)
        time_steps = int(np.ceil((time_stop - self.time) / self.dt))
        self.step_handlers += step_handlers
        try:
            fig.animation = fig.animate(self, frames=time_steps, interval=self.dt * 1000, repeat=False, verbose=verbose)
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
