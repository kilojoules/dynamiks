import warnings

from numpy import newaxis as na
from tqdm import tqdm
import matplotlib.pyplot as plt
from dynamiks.dwm.added_turbulence_models import AutoScalingIsotropicMannTurbulence, AddedTurbulenceModel,\
    SynchronizedAutoScalingIsotropicMannTurbulence
from dynamiks.dwm.particle_deficit_profiles.particle_deficit_profile import ParticleNoWakeProfile, ParticleDeficitProfile
from dynamiks.dwm.particle_motion_models import ParticleMotionModel
from dynamiks.views import XYView, Points, Grid3D
from dynamiks.visualizers.flow_visualizers import Flow2DVisualizer
from dynamiks.visualizers.visualizer_utils import InteractiveFigure, AxesInitializer, AnimationFigure, ParticleVisualizer
import numpy as np
import xarray as xr
import time
from dynamiks.dwm import step_handlers
from py_wake.superposition_models import LinearSum
from py_wake.utils.grid_interpolator import GridInterpolator
from py_wake.utils.model_utils import check_model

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

    def __init__(self, site, windTurbines,
                 wakeDeficitModel, dt, fc, wind_direction=270, d_particle=2, n_particles=100,
                 step_handlers=None, superpositionModel=LinearSum(),
                 addedTurbulenceModel=AutoScalingIsotropicMannTurbulence(),
                 particleMotionModel=ParticleMotionModel()):
        self.step_handlers = step_handlers or []

        windTurbines.flowSimulation = self
        self.n_wt = n_wt = windTurbines.position.shape[1]
        self.windTurbines = windTurbines
        self.wind_direction = wind_direction
        d_particle = d_particle * windTurbines.diameter(np.arange(n_wt))
        self.d_particle = d_particle

        self.wakeDeficitModel = wakeDeficitModel

        self.site = site
        self.step_handlers = site.step_handlers + windTurbines.step_handlers + self.step_handlers
        self.dt = float(dt)
        self.fc = fc
        self.time = 0
        self.superpositionModel = superpositionModel
        wt_pos = windTurbines.positions_xyz(270, None)
        self.center_offset = (wt_pos.max(1) + wt_pos.min(1)) / 2

        self.particle_positions_xyz = (((np.arange(n_particles)[na] * d_particle[:, na])[na] * np.array([1., 0, 0])[:, na, na]) +
                                       self.rotor_positions[:, :, na])
        self.add_model(particleMotionModel, ParticleMotionModel, "particleMotionModel")
        self.particleMotionModel = particleMotionModel  # to enable autocomplete
        self.particle_velocity_uvw = particleMotionModel.initial_speed()[:, na, na] + np.zeros((3, n_wt, n_particles))
        self.n_particles = n_particles
        self.add_model(addedTurbulenceModel, AddedTurbulenceModel, "addedTurbulenceModel")
        self.addedTurbulenceModel = addedTurbulenceModel  # enable autocomplete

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

    @property
    def rotor_positions(self):
        return self.windTurbines.rotor_positions_xyz(self.wind_direction, self.center_offset)

    @property
    def windturbine_positions(self):
        return self.windTurbines.positions_xyz(self.wind_direction, self.center_offset)

    def add_model(self, model, cls, name):
        check_model(model, cls, arg_name=name)
        if model is not None:
            model.flowSimulation = self
        setattr(self, name, model)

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
        self.time = np.round(self.time + self.dt, 6)

        dx = (self.particle_positions_xyz[0, np.arange(self.n_wt), (self.boundary_particle_index + 1) % self.n_particles] -
              self.windturbine_positions[0])  # could also be rotor_position
        m = (dx >= self.d_particle)
        rotor_positions = self.rotor_positions
        if any(m):

            # emit old boundary particle
            for i, j in enumerate(self.boundary_particle_index):
                if m[i]:
                    if not self.particleMotionModel.update_initial_speed:
                        # reset particle speed to initial speed
                        self.particle_velocity_uvw[:, i, j] = self.particleMotionModel.initial_speed(
                            self.windTurbines[i])
                    self.particle_profiles[i, j].emit()

            # update boundary_particle_index
            self.boundary_particle_index[m] = (self.boundary_particle_index[m] - 1) % self.n_particles

            # reset new boundary particle
            for i, j in enumerate(self.boundary_particle_index):
                if m[i]:
                    wt = self.windTurbines[i]
                    self.particle_profiles[i, j] = self.wakeDeficitModel.new_particle_deficit(
                        wt, self.particle_position_function(i, j))
                    # set new boundary particle speed (will update if update_initial_speed=True)
                    self.particle_velocity_uvw[:, i, j] = self.particleMotionModel.initial_speed(wt)
            self.particle_positions_xyz[:, m, self.boundary_particle_index[m]] = rotor_positions[:, m]

        # propagate active particles
        self.particle_positions_xyz, self.particle_velocity_uvw = self.particleMotionModel(
            self.particle_positions_xyz, self.particle_velocity_uvw)

        # reset boundary particle position to windTurbine rotor positions
        self.particle_positions_xyz[:,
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

    def get_windspeed(self, x, y, z, include_wakes, exclude_wake_from=[], time=None):
        return self.get_windspeed_grid(Points(x, y, z), include_wakes, exclude_wake_from, time)

    def get_windspeed_grid(self, grid, include_wakes, exclude_wake_from=[], time=None, xarray=False):
        uvw = self.site.get_windspeed_grid(grid, time)

        if include_wakes:
            if isinstance(grid, Points):
                deficit = self.get_deficit(grid.x, grid.y, grid.z, exclude_wake_from)
            else:
                deficit = self.get_deficit_grid(grid, exclude_wake_from)
            uvw -= deficit
        if xarray:
            return xr.DataArray(uvw, dims=('uvw', 'x', 'y', 'z'),
                                coords={'uvw': ['u', 'v', 'w'], 'x': grid.x, 'y': grid.y, 'z': grid.z})
        else:
            return uvw

    def get_turbulence_intensity(self, x, y, z, include_wake_turbulence):
        return self.site.get_turbulence_intensity(np.full_like(y, x), y, z)

    def get_deficit(self, x, y, z, exclude_wake_from=[]):
        # get deficit at position (x,y,z), arrays are allowed, but all must have same shape
        x, y, z = [np.atleast_1d(v) for v in [x, y, z]]
        assert np.shape(x) == np.shape(y) == np.shape(z)
        deficit = np.zeros((3,) + x.shape, dtype=float)
        i = np.array([i for i in np.arange(self.n_wt) if i not in exclude_wake_from])
        if len(i):
            for x_ in np.unique(x):
                m = x == x_
                deficit[:, m] = self.get_deficit_x(x_, y[m], z[m], i)
        return deficit

    def get_deficit_grid(self, grid, exclude_wake_from):
        # calculate deficit in a meshgrid defined by axes in grid
        # 1) get profile at (y,z) for each particle for each turbine
        # 2) interpolate to grid.x

        x, y, z = [np.atleast_1d(v) for v in [grid.x, grid.y, grid.z]]
        y_j, z_j = np.reshape(np.meshgrid(y, z, indexing='ij'), (2, -1))
        i = [i for i in np.arange(self.n_wt) if i not in exclude_wake_from]
        if len(i) == 0:
            return np.zeros((len(x), len(y), len(z)))

        def get_mask(i):
            px = self.particle_positions_xyz[0, i]
            j = np.argsort(px)
            idx = np.searchsorted(px[j], x)
            low = np.minimum(np.maximum(np.unique(idx) - 1, 0), len(px) - 2)
            high = np.minimum(np.maximum(np.unique(idx), 1), len(px) - 1)
            idx = sorted(np.unique(np.r_[low, high]))
            return j[idx]
        mask_ip = [get_mask(i) for i in i]

        def get(cls_method):
            # 1) get method result at (y,z) for needed particles for each turbine

            grid_ipyz = [
                np.array([cls_method(p, y_j - y0, z_j - z0)
                          for p, y0, z0 in zip(p_profiles[mask_p], y0s[mask_p], z0s[mask_p])])  # loop over particles
                for p_profiles, mask_p, y0s, z0s in zip(self.particle_profiles[i],
                                                        mask_ip,
                                                        *self.particle_positions_xyz[1:, i])]  # loop over wt

            # 2) interpolate to x
            def interp_x(x, px_lst, grid_pyz):
                # interpolator to interpolate between particles
                interp = GridInterpolator([np.r_[px_lst.min() - 1e-6, px_lst]],
                                          np.concatenate([grid_pyz[:1] * 0, grid_pyz]))
                return interp(np.array([x]).T, bounds='limit')
            return np.array([interp_x(x, px_lst[mask_p], grid_pyz)
                             for px_lst, grid_pyz, mask_p in
                             zip(self.particle_positions_xyz[0, i], grid_ipyz, mask_ip)])

        u_deficit_ig = get(ParticleDeficitProfile.get_profile)
        shape_ixyz = (len(i), len(x), len(y), len(z))
        shape_xyz = shape_ixyz[1:]

        if self.addedTurbulenceModel:
            R = self.windTurbines.diameter(i) / 2
            deficit_norm_gradient_i = get(ParticleDeficitProfile.get_profile_norm_gradient)

            u_norm_deficit_ig = get(ParticleDeficitProfile.get_profile_norm)
            XYZ = np.array(np.meshgrid(x, y, z, indexing='ij'))
            if (isinstance(self.addedTurbulenceModel, SynchronizedAutoScalingIsotropicMannTurbulence) and
                    isinstance(grid, Grid3D)):
                add_turb_uig = self.addedTurbulenceModel.get_turbulence_grid(
                    grid, i, u_norm_deficit_ig.reshape(shape_ixyz),
                    deficit_norm_gradient_i.reshape(shape_ixyz) * R[:, na, na, na])

            else:
                add_turb_uig = self.addedTurbulenceModel(*XYZ, i, u_norm_deficit_ig.reshape(shape_ixyz),
                                                         deficit_norm_gradient_i.reshape(shape_ixyz) * R[:, na, na, na])

            deficit_ug = np.array([self.superpositionModel(v) for v in add_turb_uig])
            deficit_ug[0] += self.superpositionModel(u_deficit_ig).reshape(shape_xyz)
            return deficit_ug

        else:
            deficit = np.zeros((3, len(x), len(y), len(z)))
            deficit[0] = self.superpositionModel(u_deficit_ig).reshape((1, len(x), len(y), len(z)))
            return deficit

    def get_deficit_x(self, x, y, z, i):
        """get sum of deficit from wind turbines, i, at single yz plane (x=x)"""
        x = float(x)
        assert len(y) == len(z)

        # for each wt, find index of the particle before and after x
        px = self.particle_positions_xyz[0, i]
        # index of most downstream particle (particles downstream of x are set far upstream)
        i0 = np.argmax(px - (px > x) * 1e10, 1)
        i1 = np.argmin(px + (px < x) * 1e10, 1)

        # exclude wt if first particle is downstream of x or last particle is upstream of x
        i_ = np.arange(len(i))
        m = (px[i_, i0] <= x) & (px[i_, i1] >= x)
        if np.any(m):
            i = i[m]
            i0, i1 = i0[m], i1[m]
        else:
            return np.zeros((3, len(y)))
        x0, y0, z0 = self.particle_positions_xyz[:, i, i0]
        x1, y1, z1 = self.particle_positions_xyz[:, i, i1]
        dx = x1 - x0
        with warnings.catch_warnings():
            # warnings.filterwarnings('ignore', r'divide by zero encountered in divide')
            warnings.filterwarnings('ignore', r'invalid value encountered in divide')
            w0 = np.where(dx != 0, ((x1 - x) / dx), 1)[:, na]

        def get(particle_method):
            v0 = np.array([particle_method(p[i0_], y - y0_, z - z0_)
                           for p, i0_, y0_, z0_ in zip(self.particle_profiles[i], i0, y0, z0)])
            v1 = np.array([particle_method(p[i1_], y - y1_, z - z1_)
                           for p, i1_, y1_, z1_ in zip(self.particle_profiles[i], i1, y1, z1)])
            return v0 * w0 + v1 * (1 - w0)
        deficit = get(ParticleDeficitProfile.get_profile)

        if self.addedTurbulenceModel:
            deficit_norm_gradient = get(ParticleDeficitProfile.get_profile_norm_gradient)
            deficit_norm = get(ParticleDeficitProfile.get_profile_norm)
            R = self.windTurbines.diameter(i) / 2
            deficit_norm_gradient_norm = deficit_norm_gradient * R[:, na]
            pos_xy = np.array([np.full_like(y, x), y, z])
            add_turb_uvw = self.addedTurbulenceModel(*pos_xy, i, deficit_norm, deficit_norm_gradient_norm)
            deficit_u = np.array([self.superpositionModel(at) for at in add_turb_uvw])
        else:
            deficit_u = np.zeros((3, len(y)))
        deficit_u[0] += self.superpositionModel(deficit)
        return deficit_u

    def _visualization_step_handlers(self, view,
                                     flowVisualizer,
                                     particleVisualizer):

        flowVisualizer.initialize(view)

        step_handlers = [AxesInitializer(ax=view.ax, xlim=view.xlim, ylim=view.ylim, axis='scaled'), flowVisualizer,
                         view.get_plot_windturbines()]
        if particleVisualizer:
            particleVisualizer.initialize(view)
            step_handlers.append(particleVisualizer)

        return step_handlers

    def visualize(self, time_stop, dt=None, view=None,
                  flowVisualizer=None,
                  particleVisualizer=None):
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())
        if flowVisualizer is None:
            flowVisualizer = Flow2DVisualizer()
        if particleVisualizer is None:
            particleVisualizer = ParticleVisualizer()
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

    def animate(self, time_stop, filename=None,
                view=None, flowVisualizer=None, particleVisualizer=None):
        view = view or XYView(z=self.windTurbines.hub_height(self.windTurbines.types).mean())
        if flowVisualizer is None:
            flowVisualizer = Flow2DVisualizer()
        if particleVisualizer is None:
            particleVisualizer = ParticleVisualizer()
        with plt.ioff():
            if view and view.ax:
                fig = AnimationFigure(view.ax.figure)

        step_handlers = self._visualization_step_handlers(view=view, flowVisualizer=flowVisualizer,
                                                          particleVisualizer=particleVisualizer)
        time_steps = int(np.ceil((time_stop - self.time) / self.dt))
        self.step_handlers += step_handlers
        try:
            fig.animation = fig.animate(self, frames=time_steps, interval=self.dt * 1000, repeat=False)
            if filename:
                fig.save(filename)
            else:  # pragma: no cover
                try:
                    assert get_ipython().__class__.__name__ == 'ZMQInteractiveShell'  # @UndefinedVariable
                    fig = fig.animation.to_jshtml()
                except (NameError, AssertionError):
                    fig.show()
        finally:
            for sh in step_handlers:
                self.step_handlers.remove(sh)
        return fig
