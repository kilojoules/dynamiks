import numpy as np
import matplotlib.pyplot as plt


class Grid3D():
    def __init__(self, x_slice, y_slice, z_slice, axes):
        self.x_slice = x_slice
        self.y_slice = y_slice
        self.z_slice = z_slice
        self.slices = [x_slice, y_slice, z_slice]

        def get(ax, s):
            if isinstance(s, slice):
                return ax[s]
            else:
                x0, dx = ax[0], ax[1] - ax[0]
                assert np.allclose(np.diff(ax), dx), "axes must be equidistant"
                return s * dx + x0

        self.x, self.y, self.z = [get(a, s) for a, s in zip(axes, [x_slice, y_slice, z_slice])]


class View2D():

    def __init__(self, x, y, z, adaptive):
        self.adaptive = adaptive
        if any([v is None for v in [x, y, z]]) and not adaptive:
            raise TypeError(
                f"Grid undefined. Please specify the grid explicitly when instantiating {self.__class__.__name__} or set adaptive to True")
        self.x = self.desired_x = x
        self.y = self.desired_y = y
        self.z = self.desired_z = z

    @property
    def XY(self):
        return np.meshgrid(*[getattr(self, n) for n in self.plane])

    def get_slices(self, x, y, z):
        def get_slice(actual, xyz):
            dactual = actual[1] - actual[0]

            desired = getattr(self, f'desired_{xyz}')
            if desired is None:
                desired = actual
            ddesired = desired[1] - desired[0]
            actual[0]
            return np.arange(int(np.floor((desired.min() - actual[0]) / dactual)),
                             int(np.floor((desired.max() - actual[0]) / dactual) + 1),
                             np.maximum(int(np.floor(ddesired / dactual)), 1)
                             )

        slices = []
        for xyz, n in zip([x, y, z], 'xyz'):
            if n in self.plane:
                slices.append(get_slice(xyz, n))
            else:
                i = np.argmin(np.abs(xyz - getattr(self, n)))
                slices.append(np.array([i]))

        self.x, self.y, self.z = [(x[1] - x[0]) * s + x[0] for x, s in zip([x, y, z], slices)]
        return slices

    def get_plot_windturbines(self, ax=None):

        return lambda fs, ax=ax: self.plot_windturbines(fs, ax)


class View1D(View2D):
    @property
    def X(self):
        return getattr(self, self.plane)

    def plot_windturbines(self, fs, ax=None):
        ""


class XView(View1D):
    plane = 'x'

    def __init__(self, y, z, x=None, adaptive=True):
        View1D.__init__(self, x, y, z, adaptive)


class YView(View1D):
    plane = 'y'

    def __init__(self, x, z, y=None, adaptive=True):
        View1D.__init__(self, x, y, z, adaptive)


class ZView(View1D):
    plane = 'Z'

    def __init__(self, x, y, z=None, adaptive=True):
        View1D.__init__(self, x, y, z, adaptive)


class XYView(View2D):
    plane = 'xy'

    def __init__(self, z, x=None, y=None, adaptive=True):
        View2D.__init__(self, x, y, z, adaptive)

    def plot_windturbines(self, fs, ax=None):
        fs.windTurbines.plot_xy(ax=ax)


class XZView(View2D):
    plane = 'xz'

    def __init__(self, y, x=None, z=None, adaptive=True):
        View2D.__init__(self, x, y, z, adaptive)

    def plot_windturbines(self, fs, ax=None):
        fs.windTurbines.plot_xz(ax=ax)


class YZView(View2D):
    plane = 'yz'

    def __init__(self, x, y=None, z=None, adaptive=True):
        View2D.__init__(self, x, y, z, adaptive)
        self.x = x

        self.adaptive = adaptive

    def plot_windturbines(self, fs, ax=None):
        fs.windTurbines.plot_yz(ax=ax)


class Points(View2D):
    def __init__(self, x, y, z):
        x, y, z = [np.atleast_1d(v) for v in [x, y, z]]
        assert len(x) == len(y) == len(z)
        View2D.__init__(self, x, y, z, adaptive=False)
