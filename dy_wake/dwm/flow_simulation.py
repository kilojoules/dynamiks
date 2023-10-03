import warnings

from numpy import newaxis as na
from py_wake.utils.grid_interpolator import GridInterpolator
from tqdm import tqdm

from dy_wake.dwm.particle_deficit_profiles.particle_deficit_profile import ParticleNoWakeProfile
from dy_wake.views import XYView, Points
from dy_wake.visualizers.flow_visualizers import Flow2DVisualizer, Flow
from dy_wake.visualizers.visualizer_utils import InteractiveFigure, AxesInitializer, ParticleProfileVisualizer,\
    AnimationFigure
import numpy as np
import time
from dy_wake.dwm import step_handlers
from py_wake.superposition_models import LinearSum


class DWMFlowSimulation():

    def __init__(self, site, windTurbines,
                 wakeDeficitModel, dt, fc, d_particle=2, n_particles=100,
                 step_handlers=None, superpositionModel=LinearSum(), particle_initial_speed=None):
        self.step_handlers = step_handlers or []

        windTurbines.flowSimulation = self
        self.n_wt = n_wt = windTurbines.position.shape[1]

        self.windTurbines = windTurbines
        d_particle = d_particle * windTurbines.diameter(np.arange(n_wt))
        self.d_particle = d_particle

        self.wakeDeficitModel = wakeDeficitModel

        self.site = site
        self.step_handlers = site.step_handlers + windTurbines.step_handlers + self.step_handlers
        self.dt = float(dt)
        self.fc = fc
        self.time = 0
        self.superpositionModel = superpositionModel

        self.particle_positions_xyz = (((np.arange(n_particles)[na] * d_particle[:, na])[na] * np.array([1., 0, 0])[:, na, na]) +
                                       self.windTurbines.rotor_position[:, :, na])
        self.particle_velocity_uvw = np.zeros((3, n_wt, n_particles), dtype=float)
        self.particle_initial_speed = particle_initial_speed
        if particle_initial_speed is None:
            particle_initial_speed = site.ws
        self.particle_velocity_uvw[0] = particle_initial_speed
        self.n_particles = n_particles
        self._last_particle_index = np.full(n_wt, -1, dtype=int)
        self.boundary_particle_index = np.zeros(n_wt, dtype=int)
        self._active_particles = np.full((n_wt, n_particles), False, dtype=bool)
        self.particle_profiles = np.array([[ParticleNoWakeProfile(
            generator=self,
            particle_position=self.particle_position_function(i, j))
            for j in range(n_particles)] for i in range(n_wt)])
        for i in range(n_wt):
            self.particle_profiles[i, 0] = self.wakeDeficitModel.new_particle_deficit(
                windTurbine=self.windTurbines[i], particle_position_function=self.particle_position_function(i, 0))

        wc = self.fc * self.dt * 2 * np.pi

        self.alpha = np.cos(wc) - 1 + np.sqrt(np.cos(wc) ** 2 - 4 * np.cos(wc) + 3)

    def particle_position_function(self, i, j):
        return lambda self=self, i=i, j=j: self.particle_positions_xyz[:, i, j].copy()

    def run(self, time_stop, verbose=False):
        steps = int(np.ceil(np.round((time_stop - self.time) / self.dt, 6)))
        it = range(steps)
        if verbose:
            it = tqdm(it)
        for _ in it:
            self.step()

    def step(self):
        self.time += self.dt

        dx = (self.particle_positions_xyz[0, np.arange(self.n_wt), (self.boundary_particle_index + 1) % self.n_particles] -
              self.windTurbines.position[0])
        m = (dx >= self.d_particle)
        if any(m):
            # emit/restart new particle
            self.boundary_particle_index[m] = (self.boundary_particle_index[m] - 1) % self.n_particles
            self.particle_positions_xyz[:, m, self.boundary_particle_index[m]] = self.windTurbines.position[:, m]

            for i, j in enumerate(self.boundary_particle_index):
                if m[i]:
                    self.particle_profiles[i, j] = self.wakeDeficitModel.new_particle_deficit(
                        self.windTurbines[i], self.particle_position_function(i, j))
                    particle_initial_speed = self.particle_initial_speed
                    if particle_initial_speed is None:
                        particle_initial_speed = self.windTurbines[i].rotor_avg_windspeed(include_wakes=True)[0, 0]
                    self.particle_velocity_uvw[:, i, j] = [particle_initial_speed, 0, 0]

        # propagate active particles
        uvw = self.site.get_windspeed(*self.particle_positions_xyz)
        self.particle_velocity_uvw += self.alpha * \
            (uvw - self.particle_velocity_uvw)  # low pass filter particle velocity
        self.particle_positions_xyz += self.particle_velocity_uvw * self.dt

        # set boundary particle position to windTurbine rotor positions
        self.particle_positions_xyz[:,
                                    np.arange(self.n_wt),
                                    self.boundary_particle_index] = self.windTurbines.rotor_position
        for step_handler in self.step_handlers:
            t = -time.time()
            if isinstance(step_handler, tuple):
                (t0, dt), step_handler = step_handler
                if self.time > t0 and np.round(self.time % dt, 6) == 0:
                    for sh in np.atleast_1d(step_handler):
                        sh(self)
            else:
                step_handler(self)
            t += time.time()
            # if t > .3:
            #    print(step_handler, t)

    def add_step_handlers(self, step_handlers, t0, dt=None):
        self.step_handlers.append(((t0, dt or self.dt), step_handlers))

    def get_windspeed(self, x, y, z, include_wakes, exclude_wake_from=[], time=None):
        return self.get_windspeed_grid(Points(x, y, z), include_wakes, exclude_wake_from, time)

    def get_windspeed_grid(self, grid, include_wakes, exclude_wake_from=[], time=None):
        uvw = self.site.get_windspeed_grid(grid, time)

        if include_wakes:
            if isinstance(grid, Points):
                uvw[0] -= self.get_deficit(grid.x, grid.y, grid.z, exclude_wake_from)
            else:
                uvw[0] -= self.get_deficit_grid(grid, exclude_wake_from)
        return uvw

    def get_turbulence_intensity(self, x, y, z, include_wake_turbulence):
        return self.site.get_turbulence_intensity(np.full_like(y, x), y, z)

    def get_deficit(self, x, y, z, exclude_wake_from=[]):
        x, y, z = [np.atleast_1d(v) for v in [x, y, z]]
        assert np.shape(x) == np.shape(y) == np.shape(z)
        deficit = np.zeros(x.shape, dtype=float)
        i = [i for i in np.arange(self.n_wt) if i not in exclude_wake_from]
        if len(i):
            for x_ in np.unique(x):
                m = x == x_
                deficit[m] = self.get_deficit_x(x_, y[m], z[m], i)
        return deficit

    def get_deficit_grid(self, grid, exclude_wake_from):
        x, y, z = [np.atleast_1d(v) for v in [grid.x, grid.y, grid.z]]
        y_j, z_j = np.reshape(np.meshgrid(y, z, indexing='ij'), (2, -1))
        i = [i for i in np.arange(self.n_wt) if i not in exclude_wake_from]
        if len(i) == 0:
            return np.zeros((len(x), len(y), len(z)))
        deficit_grid_ipyz = [np.array([p.get_profile(y_j - y0, z_j - z0)
                                       for p, y0, z0 in zip(p_profiles, y0s, z0s)])
                             for p_profiles, y0s, z0s in zip(self.particle_profiles[i], *self.particle_positions_xyz[1:, i])]

        def get_interp(px, deficit_grid_pyz):
            i = np.argsort(px)
            return GridInterpolator([np.r_[px.min() - 1e-6, px[i]]],
                                    np.concatenate([deficit_grid_pyz[:1] * 0, deficit_grid_pyz[i]]))
        deficits_interp_i = [get_interp(px, deficit_grid_pyz)
                             for px, deficit_grid_pyz in zip(self.particle_positions_xyz[0], deficit_grid_ipyz)]
        deficit_i = np.array([deficit_interp(np.array([x]).T, bounds='limit') for deficit_interp in deficits_interp_i])
        return self.superpositionModel(deficit_i).reshape((len(x), len(y), len(z)))

    def get_deficit_x(self, x, y, z, i):
        """get sum of deficit from wind turbines, i, at single yz plane (x=x)"""
        return self.superpositionModel(self._get_deficits_xi(x, y, z, i))  # superposition of deficits

    def _get_deficits_xi(self, x, y, z, i):
        """get deficit from wind turbines, i, at single yz plane (x=x)"""
        x = float(x)

        # find position of the particle before (emitted from each wt)
        px = self.particle_positions_xyz[0, i]
        i0 = np.argmax(px - (px > x) * 1e10, 1)
        x0, y0, z0 = self.particle_positions_xyz[:, i, i0]
        # find position of the particle after (emitted from each wt)
        i1 = np.argmin(px + (px < x) * 1e10, 1)
        x1, y1, z1 = self.particle_positions_xyz[:, i, i1]
        dx = x1 - x0
        with warnings.catch_warnings():
            # warnings.filterwarnings('ignore', r'divide by zero encountered in divide')
            warnings.filterwarnings('ignore', r'invalid value encountered in divide')
            w0 = np.where(dx != 0, ((x1 - x) / dx), 1)[:, na]

        out = ((x < px.min(1)) | (x > px.max(1)))[:, na]
        w0[out] = 0
        w1 = np.where(out, 0, 1 - w0)

        deficit0 = [p[i0_].get_profile(y - y0, z - z0)
                    for p, i0_, y0, z0 in zip(self.particle_profiles[i], i0, y0, z0)]
        deficit1 = [p[i1_].get_profile(y - y1, z - z1)
                    for p, i1_, y1, z1 in zip(self.particle_profiles[i], i1, y1, z1)]
        deficit = deficit0 * w0 + deficit1 * w1
        return deficit

    def _visualization_step_handlers(self, fig, xlim=None, ylim=None,
                                     view=None, particleProfileVisualizer=None, **fig_kw):
        ax = fig.gca()
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())
        xy_flow2DVisualizer = Flow2DVisualizer(ax=ax, view=view, flow2d=Flow(uvw='u', include_wakes=True))

        step_handlers = [AxesInitializer(ax=ax, xlim=xlim, ylim=ylim, axis='scaled'), xy_flow2DVisualizer,
                         view.get_plot_windturbines(ax)]

        if particleProfileVisualizer is None:
            particleProfileVisualizer = ParticleProfileVisualizer(ax)
        if particleProfileVisualizer:
            step_handlers.append(particleProfileVisualizer)
        step_handlers.append(fig)
        return step_handlers

    def visualize(self, time_stop, xlim=None, ylim=None, view=None, particleProfileVisualizer=None, **fig_kw):
        fig = InteractiveFigure(**fig_kw)
        step_handlers = self._visualization_step_handlers(fig, xlim=xlim, ylim=ylim,
                                                          view=view, particleProfileVisualizer=particleProfileVisualizer)

        self.step_handlers += step_handlers
        try:
            self.run(time_stop)
        finally:
            for sh in step_handlers:
                self.step_handlers.remove(sh)
        return fig

    def animate(self, time_stop, filename=None, xlim=None, ylim=None,
                view=None, particleProfileVisualizer=None, **fig_kw):
        fig = AnimationFigure(**fig_kw)
        step_handlers = self._visualization_step_handlers(fig, xlim=xlim, ylim=ylim,
                                                          view=view, particleProfileVisualizer=particleProfileVisualizer)
        time_steps = int(np.ceil((time_stop - self.time) / self.dt))
        self.step_handlers += step_handlers
        try:
            fig.animation = fig.animate(self, frames=time_steps, interval=self.dt * 1000, repeat=False)
            if filename:
                fig.save(filename)
            else:  # pragma: no cover
                try:
                    assert get_ipython().__class__.__name__ == 'ZMQInteractiveShell'
                    fig = fig.animation.to_jshtml()
                except (NameError, AssertionError):
                    fig.show()
        finally:
            for sh in step_handlers:
                self.step_handlers.remove(sh)
        return fig
