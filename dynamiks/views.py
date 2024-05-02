import numpy as np
import matplotlib.pyplot as plt
from py_wake.wind_turbines import WindTurbines as WindTurbinesPW
from dynamiks.utils.geometry import get_east_north_height


class View():
    def __init__(self, x, y, z, ax=None):
        self.x = x
        self.y = y
        self.z = z
        self._ax = ax

    def __getitem__(self, s):
        return [self.x, self.y, self.z][s]

    @property
    def view_plane(self):
        return self.plane

    @property
    def ax(self):
        if self._ax is None:
            self._ax = plt.figure().gca()
        return self._ax

    @ax.setter
    def ax(self, value):
        self._ax = value


class Points(View):
    plane = 'i'

    def __init__(self, x, y, z):
        x, y, z = [np.atleast_1d(v) for v in [x, y, z]]
        assert len(x) == len(y) == len(z)
        View.__init__(self, x, y, z)

    def get_coords(self, flowSimulation):
        return {'i': np.arange(len(self[0]))}

    def __getitem__(self, s):
        return np.array([self.x, self.y, self.z])[s]

    # @property
    # def shape(self):
    #     return (len(self.x),)

    @property
    def XYZ(self):
        return self

    def get_ax_init_kwargs(self):
        return dict(ax=self.ax, ylabel=self.plane[0], axis='auto')


class Grid(View):

    def __init__(self, x, y, z, adaptive, ax):
        if any([v is None for v in [x, y, z]]) and not adaptive:
            raise TypeError(
                f"Grid undefined. Please specify the grid explicitly when instantiating {self.__class__.__name__} or set adaptive to True")

        View.__init__(self, x, y, z, ax)
        self.desired_x = x
        self.desired_y = y
        self.desired_z = z
        self.adaptive = adaptive

    @property
    def shape(self):
        return np.shape(self.x) + np.shape(self.y) + np.shape(self.z)

    @property
    def XYZ(self):
        return np.reshape(np.meshgrid(self.x, self.y, self.z, indexing='ij'), (3,) + self.shape)

    def get_coords(self, flowSimulation):
        return {n: self['xyz'.index(n)] for n in self.plane}

    def get_slices(self, x, y, z, mirror_xyz):
        def get_slice(actual, xyz, mirror):
            dactual = np.round(actual[1] - actual[0], 10)
            desired = getattr(self, f'desired_{xyz}')
            if desired is None:
                desired = actual
            ddesired = desired[1] - desired[0]
            idx = np.arange(int(np.floor((desired.min() - actual[0]) / dactual)),
                            int(np.floor((desired.max() - actual[0]) / dactual) + 1),
                            np.maximum(int(np.floor(ddesired / dactual)), 1))
            axis = np.round(dactual * idx + actual[0], 10)
            N = len(actual)
            if mirror:
                N1 = N - 1
                idx = N1 - np.abs(idx % (2 * N1) - N1)
            else:
                idx = idx % N
            return idx, axis

        slices, axes_lst = [], []
        for xyz, n, mirror in zip([x, y, z], 'xyz', mirror_xyz):
            if n in self.plane:
                s, axis = get_slice(xyz, n, mirror)
                slices.append(s)
            else:
                i = np.argmin(np.abs(xyz - getattr(self, n)))
                slices.append(np.array(i))
                axis = (xyz[1] - xyz[0]) * np.array(i) + xyz[0]
            axes_lst.append(axis)

        self.x, self.y, self.z = axes_lst
        return slices

    def get_plot_windturbines(self):
        return lambda fs, self=self: self.plot_windturbines(fs)


class GridSlice3D(Grid):
    def __init__(self, x_slice, y_slice, z_slice, axes):
        self.x_slice = x_slice
        self.y_slice = y_slice
        self.z_slice = z_slice
        self.slices = [x_slice, y_slice, z_slice]
        self.plane = 'xyz'

        def get(ax, s):
            if isinstance(s, slice):
                return ax[s]
            else:
                x0, dx = ax[0], ax[1] - ax[0]
                assert np.allclose(np.diff(ax), dx), "axes must be equidistant"
                return s * dx + x0
        Grid.__init__(self, *[get(a, s) for a, s in zip(axes, [x_slice, y_slice, z_slice])], adaptive=True, ax=None)


class View2D(Grid):

    def __init__(self, x, y, z, adaptive, ax, xlim, ylim):
        Grid.__init__(self, x, y, z, adaptive, ax)
        self.xlim = xlim or (getattr(self, self.plane[0]) is not None and getattr(self, self.plane[0])[[0, -1]])
        self.ylim = ylim or (getattr(self, self.plane[1]) is not None and getattr(self, self.plane[1])[[0, -1]])

    def XY(self, *_):
        return np.meshgrid(*[getattr(self, n) for n in self.plane])

    def get_ax_init_kwargs(self):
        return dict(ax=self.ax, xlim=self.xlim, ylim=self.ylim,
                    xlabel=self.plane[0], ylabel=self.plane[1], axis='scaled')


class View1D(Grid):
    def __init__(self, x, y, z, adaptive, ax, xlim):
        x = self.desired_x = [np.asarray(x), None][x is None]
        y = self.desired_y = [np.asarray(y), None][y is None]
        z = self.desired_z = [np.asarray(z), None][z is None]
        Grid.__init__(self, x, y, z, adaptive=adaptive, ax=ax)
        self.adaptive = adaptive

        self.xlim = xlim or (getattr(self, self.plane[0]) is not None and getattr(self, self.plane[0])[[0, -1]])
        self.ylim = None

    @property
    def X(self):
        return getattr(self, self.plane)

    def plot_windturbines(self, fs, ax=None):
        ""

    def get_ax_init_kwargs(self):
        return dict(ax=self.ax, xlim=self.xlim, xlabel=self.plane[0], axis='auto')


class XView(View1D):
    plane = 'x'

    def __init__(self, y, z, x=None, adaptive=True, ax=None, xlim=None):
        View1D.__init__(self, x, y, z, adaptive, ax, xlim)


class YView(View1D):
    plane = 'y'

    def __init__(self, x, z, y=None, adaptive=True, ax=None, ylim=None):
        View1D.__init__(self, x, y, z, adaptive, ax, ylim)


class ZView(View1D):
    plane = 'z'

    def __init__(self, x, y, z=None, adaptive=True, ax=None, zlim=None):
        View1D.__init__(self, x, y, z, adaptive, ax, zlim)

    def get_ax_init_kwargs(self):
        return dict(ax=self.ax, ylim=self.xlim, ylabel=self.plane[0], axis='auto')


class XYView(View2D):
    plane = 'xy'

    def __init__(self, z, x=None, y=None, adaptive=True, ax=None, xlim=None, ylim=None):
        View2D.__init__(self, x, y, z, adaptive, ax, xlim, ylim)

    def plot_windturbines(self, fs):
        wt = fs.windTurbines
        x, y = wt.positions_xyz(fs.wind_direction, fs.center_offset)[:2]
        yaw, tilt = wt.yaw_tilt()
        WindTurbinesPW.plot_xy(wt, x, y, types=wt.types, wd=270, ax=self.ax, yaw=yaw, tilt=tilt)


class EastNorthView(View2D):
    plane = 'xy'
    view_plane = 'en'

    def __init__(self, z, east=None, north=None, adaptive=True, ax=None, east_lim=None, north_lim=None):
        View2D.__init__(self, east, north, z, adaptive, ax, east_lim, north_lim)

    def XY(self, wind_direction, center_offset):
        X, Y = np.meshgrid(*[getattr(self, n) for n in self.plane])
        return get_east_north_height([X, Y, X * 0], wind_direction, center_offset)[:2]

    def plot_windturbines(self, fs, ax=None):
        wt = fs.windTurbines
        x, y = wt.position[:2]
        WindTurbinesPW.plot_xy(wt, x, y, types=wt.types, wd=fs.wind_direction, ax=self.ax)

    def get_coords(self, flowSimulation):
        XY = self.XY(flowSimulation.wind_direction, flowSimulation.center_offset)
        return {**View2D.get_coords(self, flowSimulation), 'e': (('x', 'y'), XY[0].T), 'n': (('x', 'y'), XY[1].T)}

    def get_ax_init_kwargs(self):
        return {**View2D.get_ax_init_kwargs(self), 'xlabel': 'east', 'ylabel': 'north'}


class XZView(View2D):
    plane = 'xz'

    def __init__(self, y, x=None, z=None, adaptive=True, ax=None, xlim=None, zlim=None):
        View2D.__init__(self, x, y, z, adaptive, ax, xlim, zlim)

    def plot_windturbines(self, fs):
        wt = fs.windTurbines
        x, z = wt.positions_xyz(fs.wind_direction, fs.center_offset)[[0, 2]]
        WindTurbinesPW.plot_yz(wt, x, z, types=wt.types, wd=180, ax=self.ax)


class YZView(View2D):
    plane = 'yz'

    def __init__(self, x, y=None, z=None, adaptive=True, ax=None, ylim=None, zlim=None):
        View2D.__init__(self, x, y, z, adaptive, ax, ylim, zlim)
        self.x = x

        self.adaptive = adaptive

    def plot_windturbines(self, fs):
        wt = fs.windTurbines
        y, z = wt.positions_xyz(fs.wind_direction, fs.center_offset)[[1, 2]]
        WindTurbinesPW.plot_yz(wt, y, z, types=wt.types, wd=270, ax=self.ax)


class XYZView(Grid):
    plane = 'xyz'

    def __init__(self, x, y, z, adaptive=True):
        Grid.__init__(self, x, y, z, adaptive, ax=None)

    def get_ax_init_kwargs(self):
        return {'ax': self.ax}
