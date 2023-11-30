import numpy as np
from hipersim._hipersim import MannTurbulenceField
from numpy import newaxis as na
from hipersim.turbgen.spectral_tensor import MannTurbulenceInput
import os


class AddedTurbulenceModel():
    ""


class IsotropicMannTurbulence(AddedTurbulenceModel):

    def __init__(self, mannTurbulenceField, km1=0.6, km2=0.35):
        self.mannTurbulenceField = mannTurbulenceField
        self.km1 = km1
        self.km2 = km2

    def to_netcdf(self, folder='', filename=None):
        self.mannTurbulenceField.to_netcdf(folder, filename)

    @staticmethod
    def from_netcdf(filename, km1=0.6, km2=0.35):
        mtf = MannTurbulenceField.from_netcdf(filename)
        return IsotropicMannTurbulence(mannTurbulenceField=mtf, km1=km1, km2=km2)

    @staticmethod
    def generate(D, Nxyz=(128, 128, 128), seed=1, km1=0.6, km2=0.35, cache_spectra_tensor=False):
        dxyz = np.array([2.5, 1, 1]) * D / Nxyz
        mtf = MannTurbulenceField.generate(
            alphaepsilon=1, L=D / 16., Gamma=0, Nxyz=Nxyz, dxyz=dxyz, seed=seed,
            HighFreqComp=False, double_xyz=(0, 0, 0), cache_spectral_tensor=cache_spectra_tensor)
        return IsotropicMannTurbulence(mannTurbulenceField=mtf, km1=km1, km2=km2)

    def scale(self, U, target_std=1):
        # to scale the turbulence, we need to calculate the variance of the spectra
        # from a lower cut-off frequency (which corresponds to the Lx / transport speed) and up
        Lx = (self.mannTurbulenceField.Nxyz[0] - 1) * self.mannTurbulenceField.dxyz[0]
        T = Lx / U
        self.mannTurbulenceField.scale_TI(ti=target_std, U=1, T=T)  # U=1 as ti=target_std for U=1

    def __call__(self, x, y, z, src_wt, deficit_norm, deficit_norm_gradient):
        added_turb_weight = self.km1 * (np.abs(deficit_norm) + self.km2 * np.abs(deficit_norm_gradient))
        s = np.r_[3, len(src_wt), [1] * len(x.shape)]
        x, y, z = np.array([x, y, z])[:, na] - self.flowSimulation.rotor_positions[:, src_wt].reshape(s)
        x = x - self.flowSimulation.site.ws * self.flowSimulation.time
        add_turb_uvw = np.moveaxis(self.mannTurbulenceField(x, y, z), -1, 0)
        return add_turb_uvw * added_turb_weight[na]


class AutoScalingIsotropicMannTurbulence(IsotropicMannTurbulence):
    _flowSimulation = None

    def __init__(self, cache_field=True):
        self.cache_field = cache_field
        IsotropicMannTurbulence.__init__(self, mannTurbulenceField=None)

    def initialize(self, dxyz, Nxyz=(128, 128, 128), seed=1):
        fs = self.flowSimuation
        D = np.max(fs.windTurbines.diameter())

        kwargs = dict(alphaepsilon=1, L=D / 16., Gamma=0, Nxyz=Nxyz, dxyz=dxyz, seed=seed,
                      HighFreqComp=0, double_xyz=(0, 0, 0))
        fn = MannTurbulenceInput(**kwargs, generator='Hipersim').name + ".nc"
        if self.cache_field:
            if os.path.isfile(fn):
                self.mannTurbulenceField = MannTurbulenceField.from_netcdf(fn)
            else:
                self.mannTurbulenceField = MannTurbulenceField.generate(**kwargs)
                self.to_netcdf()
        else:
            self.mannTurbulenceField = MannTurbulenceField.generate(**kwargs)
        self.scale(U=fs.site.ws)

    @property
    def flowSimuation(self):
        return self._flowSimulation

    @flowSimuation.setter
    def flowSimulation(self, flowSimulation):
        self._flowSimulation = flowSimulation
        Nxyz = [128] * 3
        D = np.max(flowSimulation.windTurbines.diameter())
        dxyz = np.array([2.5, 1, 1]) * D / Nxyz
        self.initialize(dxyz, Nxyz)


class SynchronizedAutoScalingIsotropicMannTurbulence(AutoScalingIsotropicMannTurbulence):

    @AutoScalingIsotropicMannTurbulence.flowSimuation.setter
    def flowSimulation(self, flowSimulation):
        self._flowSimulation = flowSimulation
        seed = 1
        self.initialize(dxyz=flowSimulation.site.turbulenceField.dxyz, seed=seed)
        np.random.seed(seed)
        self.ioffsets = np.random.random_integers(0, 127, (3, flowSimulation.n_wt)) * 0
        self.offsets = self.ioffsets * np.asarray(self.mannTurbulenceField.dxyz)[:, na]

    def __call__(self, x, y, z, src_wt, deficit_norm, deficit_norm_gradient):
        s = np.r_[3, len(src_wt), [1] * len(x.shape)]
        x, y, z = np.array([x, y, z])[:, na] + self.offsets[:, src_wt].reshape(s)
        added_turb_weight = self.km1 * (np.abs(deficit_norm) + self.km2 * np.abs(deficit_norm_gradient))
        x = x - self.flowSimulation.site.ws * self.flowSimulation.time
        add_turb_uvw = np.moveaxis(self.mannTurbulenceField(x, y, z), -1, 0)
        return add_turb_uvw * added_turb_weight[na]

    def get_turbulence_grid(self, grid, src_wt, deficit_norm, deficit_norm_gradient):
        added_turb_weight = self.km1 * (np.abs(deficit_norm) + self.km2 * np.abs(deficit_norm_gradient))

        def get_idx(s, N_big, N_micro, offset):
            if isinstance(s, slice):
                s = np.arange(N_big)[s]
            return ((s[na] + offset[:, na]) % N_micro)
        idx = [get_idx(s, N, 128, o)
               for s, N, o in zip(grid.slices, self._flowSimulation.site.turbulenceField.Nxyz, self.ioffsets[:, src_wt])]
        add_turb_uvw = self.mannTurbulenceField.uvw
        add_turb_uvw = np.moveaxis([add_turb_uvw[np.ix_([0, 1, 2], idx[0][j], idx[1][j], idx[2][j])]
                                    for j in range(len(src_wt))], 0, 1)
        # Alternative without loop. Same speed
        # add_turb_uvw[np.arange(3)[:, na, na, na, na], idx[0][na, :, :, na, na],
        #             idx[1][na, :, na, :, na], idx[2][na, :, na, na, :]]

        return add_turb_uvw * added_turb_weight[na]
