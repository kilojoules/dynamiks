from abc import abstractmethod, ABC
import numpy as np
from dynamiks.visualizers.visualizer_utils import color_lst
from dynamiks.utils.geometry import get_east_north_height, get_xyz
from itertools import product


class Visualizer(ABC):

    def initialize(self, ax, view=None):
        self.ax = ax
        if view:
            self.xy_index = ['xyz'.index(c) for c in view.plane]
            self.view = view

    @abstractmethod
    def __call__(self, flowSimulation):
        ""


class WindTurbineVisualizer(Visualizer):
    def __call__(self, flowSimulation):
        flowSimulation.windTurbines.plot_windTurbines(
            flowSimulation, view=self.view, ax=self.ax)


class WindDirectionVisualizer(Visualizer):
    def __init__(self, x, y, z, scale=1):
        x, y = [np.atleast_1d(xy) for xy in [x, y]]
        assert len(x) == len(y)
        self.x = x
        self.y = y
        self.z = np.zeros_like(x) + z
        self.scale = scale

    def __call__(self, flowSimulation):
        x, y, z = xyz = get_xyz(
            [self.x, self.y, self.z], flowSimulation.wind_direction, flowSimulation.center_offset)
        if self.view.view_plane == 'en':
            u, v, w = flowSimulation.get_windspeed(xyz, include_wakes=False)
            theta = np.deg2rad(270 - flowSimulation.wind_direction)
            uvw = np.array([np.cos(theta) * u - np.sin(theta) * v, np.sin(theta) * u + np.cos(theta) * v, w])
            x, y, z = xyz = [self.x, self.y, self.z]
        else:
            uvw = flowSimulation.get_windspeed(xyz, include_wakes=False)
        for x, y, uvw in zip(x, y, uvw.T):
            self.ax.arrow(
                x, y, *[uvw[i] * self.scale for i in self.xy_index], width=10, color='k', zorder=32)


class ParticleVisualizer(Visualizer):
    def __init__(self, deficit_profile=False, velocity=False):
        Visualizer.__init__(self)
        self.deficit_profile = deficit_profile
        self.velocity = velocity

    def __call__(self, flowSimulation):
        from dynamiks.views import EastNorthView
        fs = flowSimulation

        # index of first, x, and second, y, axis
        ax = self.ax
        for i in range(fs.n_wt):
            c = color_lst[i % len(color_lst)]
            xy = fs.particle_position_xip[self.xy_index, i]

            xy = np.roll(xy, -fs.boundary_particle_index[i], 1)

            if isinstance(self.view, EastNorthView):
                xy = get_east_north_height(
                    [xy[0], xy[1], xy[0] * 0], fs.wind_direction, fs.center_offset)[:2]

            x, y = xy  # [:, np.argsort(xy[0])]

            style = ['.-', '.'][self.velocity]

            ax.plot(x, y, style, color=c)

            if self.deficit_profile:
                for j, (x, y) in enumerate(xy.T):
                    # TODO: 5x max(R)???
                    assert self.view.plane == 'xy', f'requested plane {self.view.plane} and only xy is implemented'
                    hcw = np.linspace(-5 * 40, 5 * 40)
                    deficit = fs.windTurbinesParticles[i].particles[0][j].get_profile(
                        x, hcw, 0)

                    ax.plot(x + deficit * 10, y + hcw, color=c)

            if self.velocity:
                u, v = fs.particle_velocity_uip[self.xy_index, i]
                if isinstance(self.view, EastNorthView):
                    u, v = get_east_north_height(
                        [u, v, u * 0], fs.wind_direction, np.array([0, 0, 0]))[:2]
                ax.quiver(*xy, u, v, color=c, zorder=32)


class DataDumperVisualizer(Visualizer):
    def __init__(self, dataDumper):
        self.dataDumper = dataDumper

    def __call__(self, flowSimulation):
        labels = [", ".join(l) for l in product(*[[f'{v}' for v in v_lst]
                                                  for k, v_lst in self.dataDumper.coords.items()])]
        for d, l in zip(np.atleast_2d(np.squeeze(self.dataDumper.data)).T, labels):
            self.lines = self.ax.plot(self.dataDumper.time, d, label=l)
        self.ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
