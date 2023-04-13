from py_wake.utils.grid_interpolator import GridInterpolator
import xarray as xr
import numpy as np
from pathlib import Path
from numpy import newaxis as na


class RandomTurbulence():
    def __init__(self, ti, ws, seed=12345, uvw_scaling=[1, .8, .5]):
        self.sigma = ti * ws * np.array(uvw_scaling)
        self.rng = np.random.default_rng(seed)

    def __call__(self, x, *_, **__):
        if np.any(self.sigma > 0):
            return (self.rng.standard_normal((3,) + np.shape(x)).T * self.sigma).T
        else:
            return np.zeros((3,) + np.shape(x))


class TurbulenceField():

    def __init__(self, dataArray):

        self.dataArray = da = dataArray
        self.x, self.y, self.z = da.x.values, da.y.values, da.z.values
        self.values = da.transpose('x', 'y', 'z', 'uvw').values
        self.interpolator = GridInterpolator([self.x, self.y, self.z],
                                             self.values,
                                             bounds='limit')

    def __call__(self, x, y, z):
        assert np.shape(x) == np.shape(y) == np.shape(z)
        return self.interpolator(np.moveaxis([x, y, z], 0, -1).reshape(-1, 3)).T.reshape((3,) + x.shape)

    def save(self, folder='', name=None):
        self.dataArray.to_netcdf(Path(folder) / (name or self.dataArray.attrs['name']))

    @staticmethod
    def args2da(u, v, w, Nx, Ny, Nz, dx, dy, dz, attrs={}):
        return xr.DataArray(np.array([u, v, w]), dims=('uvw', 'x', 'y', 'z'),
                            coords={'x': np.arange(Nx) * dx, 'y': np.arange(Ny) * dy, 'z': np.arange(Nz) * dz,
                                    'uvw': ['u', 'v', 'w']},
                            attrs=attrs)

    @classmethod
    def from_args(cls, u, v, w, Nx, Ny, Nz, dx, dy, dz, attrs={}):
        da = cls.args2da(u, v, w, Nx, Ny, Nz, dx, dy, dz, attrs)
        return cls(da)


class MannTurbulenceField(TurbulenceField):
    def __init__(self, dataArray, transport_speed, offset):
        self.transport_speed = transport_speed
        self.offset = offset
        for k in ['ae23', 'L', 'G']:
            assert k in dataArray.attrs, k
        TurbulenceField.__init__(self, dataArray)

    ae23 = property(lambda self: self.dataArray.attrs['ae23'])
    L = property(lambda self: self.dataArray.attrs['L'])
    G = property(lambda self: self.dataArray.attrs['G'])

    def get_axes(self, time):
        return self.x + self.offset[0] + self.transport_speed * time, self.y + self.offset[1], self.z + self.offset[2]

    def __call__(self, x, y, z, time):
        x = x - self.offset[0] - self.transport_speed * time
        y = y - self.offset[1]
        z = z - self.offset[2]
        return TurbulenceField.__call__(self, x, y, z)

    @staticmethod
    def from_netcdf(filename, transport_speed, offset):
        return MannTurbulenceField(xr.load_dataarray(filename), transport_speed, offset)

    @staticmethod
    def from_hipersim(transport_speed, offset, ae23=1.0, L=29.4, G=3.9, seed=1,
                      Nx=8192, Ny=32, Nz=32, dx=1, dy=1, dz=1, hfc=0,
                      double_y=False, double_z=False):
        from hipersim.turbgen import turbgen  # @UnresolvedImport
        T = turbgen.turb_field(ae23=ae23, L=L, G=G, seed=seed,
                               Nx=Nx, Ny=Ny, Nz=Nz,
                               dx=dx, dy=dy, dz=dz,
                               hfc=hfc, TurbOptions={'double_y': double_y, 'double_z': double_z})
        u, v, w = T.generate()
        attrs = {'ae23': ae23, 'L': L, 'G': G, 'Generator': 'Hipersim', 'seed': seed,
                 'hfc': hfc,
                 'name': "hipersim_mann_l%.1f_ae%.4f_g%.1f_h%d_%dx%dx%d_%.3fx%.2fx%.2f_s%04d.nc" % (
                     L, ae23, G, hfc, Nx, Ny, Nz, dx, dy, dz, seed)}
        da = MannTurbulenceField.args2da(u, v, w, Nx, Ny, Nz, dx, dy, dz, attrs)
        return MannTurbulenceField(dataArray=da, transport_speed=transport_speed, offset=offset)

    def spectrum_TI(self, U, T=600, sample_frq=10):
        from hipersim.turbgen.mannspectrum import MannSpectrum_TableLookup
        k_low, k_high = 2 * np.pi / (U * np.array([T, 1 / sample_frq]))
        k1 = 10 ** (np.linspace(np.log10(k_low), np.log10(k_high), 1000))

        k, Psi = MannSpectrum_TableLookup(gamma_par=self.G, L=self.L, alphaepsilon=self.ae23, kinput=k1)
        spectrum_u_var = np.trapz(2 * Psi[0], k1)
        return np.sqrt(spectrum_u_var) / U

    def scale(self, TI, U, T=600, sample_frq=10):
        spectrum_std = (self.spectrum_TI(U=U, T=T, sample_frq=sample_frq) * U)
        target_std = (TI * U)
        scale = target_std / spectrum_std
        self.dataArray *= scale
        self.dataArray.attrs['ae23'] *= scale**2  # scales the variance

    # def __call__(self, x, y, z):
    #     dx, dy, dz = self.x[1] - self.x[0], self.z[1] - self.z[0], self.z[1] - self.z[0]
    #     ui = np.array([[0, 0, 0, 0, 1, 1, 1, 1],
    #                    [0, 0, 1, 1, 0, 0, 1, 1],
    #                    [0, 1, 0, 1, 0, 1, 0, 1]]).T
    #     V = np.moveaxis([self.u, self.v, self.w], 0, -1)
    #     xpi = np.array([x, y, z]) / [dx, dy, dz]
    #     xpif, xpi0 = np.modf(xpi)
    #     xif, yif, zif = xpif.T[:, :, na]
    #     indexes = (ui.T[:, :, na] + xpi0.T[:, na]).astype(int)
    #     v000, v001, v010, v011, v100, v101, v110, v111 = V[tuple(indexes)]
    #     v_00 = v000 + (v100 - v000) * xif
    #     v_01 = v001 + (v101 - v001) * xif
    #     v_10 = v010 + (v110 - v010) * xif
    #     v_11 = v011 + (v111 - v011) * xif
    #     v__0 = v_00 + (v_10 - v_00) * yif
    #     v__1 = v_01 + (v_11 - v_01) * yif
    #
    #     return (v__0 + (v__1 - v__0) * zif)
