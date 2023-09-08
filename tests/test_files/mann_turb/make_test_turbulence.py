from dy_wake.sites.turbulence_fields import MannTurbulenceField
from dy_wake.utils.test_utils import tfp
import hipersim

if __name__ == '__main__':
    mtf = hipersim.MannTurbulenceField.generate(
        alphaepsilon=1, L=29.4, Gamma=3.9,
        Nxyz=(256, 8, 8), dxyz=(1, 1, 1), seed=1, HighFreqComp=0, double_xyz=(0, 0, 0))
    mtf.to_netcdf(tfp + 'mann_turb')

    mtf = hipersim.MannTurbulenceField.generate(
        alphaepsilon=1, L=29.4, Gamma=3.9,
        Nxyz=(1024, 128, 32), dxyz=(3.2, 3.2, 3.2), seed=1, HighFreqComp=0, double_xyz=(0, 0, 0))

    mtf.to_netcdf(tfp + 'mann_turb')
