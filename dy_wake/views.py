import numpy as np
import matplotlib.pyplot as plt


class View2D():

    def __init__(self, x, y, z, adaptive):
        self.adaptive = adaptive
        if any([v is None for v in [x, y, z]]) and not adaptive:
            raise TypeError(
                f"Grid undefined. Please specify the grid explicitly when instantiating {self.__class__.__name__} or set adaptive to True")
        self.x = x
        self.y = y
        self.z = z

    def get_axis(self, v_min, v_max, dv):
        if v_min is None or v_max is None or dv is None:
            return None
        else:
            return np.arange(v_min, v_max + dv, dv)

    @property
    def XY(self):
        return np.meshgrid(*[getattr(self, n) for n in self.plane])
        # return np.meshgrid(*[getattr(self, n) for n in self.plane])

    # def adapt_grid(self, x, y, z, offset):
    #     ox, oy, oz = offset
    #     slices = self.get_slices(x + ox, y + oy, z + oz)
    #     self.x, self.y, self.z = x[slices[0]] + ox, y[slices[1]] + oy, z[slices[2]] + oz
    #     return slices
    def adapt_grid(self, x, y, z):

        slices = self.get_slices(x, y, z)
        self.x, self.y, self.z = x[slices[0]], y[slices[1]], z[slices[2]]
        return slices

    def get_slices(self, x, y, z):
        def get_slice(actual, xyz):
            dactual = actual[1] - actual[0]
            desired = getattr(self, xyz)
            if desired is None:
                desired = actual
            ddesired = desired[1] - desired[0]
            return slice(np.searchsorted(actual, desired.min()),
                         np.searchsorted(actual, desired.max()) + 1,
                         np.maximum(int(np.floor(ddesired / dactual)), 1))

        slices = []
        for xyz, n in zip([x, y, z], 'xyz'):
            if n in self.plane:
                slices.append(get_slice(xyz, n))
            else:
                i = np.argmin(np.abs(xyz - getattr(self, n)))
                slices.append(slice(i, i + 1))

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

    def __init__(self, y, z, x_min=None, x_max=None, dx=None, adaptive=True):
        View1D.__init__(self, self.get_axis(x_min, x_max, dx), y, z, adaptive)
        self.x_min = x_min
        self.x_max = x_max
        self.dx = dx


class YView(View1D):
    plane = 'y'

    def __init__(self, x, z, y_min=None, y_max=None, dy=None, adaptive=True):
        View1D.__init__(self, x, self.get_axis(y_min, y_max, dy), z, adaptive)
        self.y_min = y_min
        self.y_max = y_max
        self.dy = dy


class XYView(View2D):
    plane = 'xy'

    def __init__(self, z, x=None, y=None, adaptive=True):
        View2D.__init__(self, x, y, z, adaptive)

    def plot_windturbines(self, fs, ax=None):
        fs.windTurbines.plot_xy(ax=ax)


class XZView(View2D):
    plane = 'xz'

    def __init__(self, y, x_min=None, x_max=None, z_min=None, z_max=None, dx=None, dz=None, adaptive=True):
        View2D.__init__(self, self.get_axis(x_min, x_max, dx), y, self.get_axis(z_min, z_max, dz), adaptive)
        self.x_min = x_min
        self.x_max = x_max
        self.z_min = z_min
        self.z_max = z_max
        self.dx = dx
        self.dz = dz
        self.adaptive = adaptive

    def plot_windturbines(self, fs, ax=None):
        fs.windTurbines.plot_xz(ax=ax)


class YZView(View2D):
    plane = 'yz'

    def __init__(self, x, y_min=None, y_max=None, z_min=None, z_max=None, dy=None, dz=None, adaptive=True):
        View2D.__init__(self, x, self.get_axis(y_min, y_max, dy), self.get_axis(z_min, z_max, dz), adaptive)
        self.x = x
        self.y_min = y_min
        self.y_max = y_max
        self.z_min = z_min
        self.z_max = z_max
        self.dy = dy
        self.dz = dz
        self.adaptive = adaptive

    def plot_windturbines(self, fs, ax=None):
        fs.windTurbines.plot_yz(ax=ax)
