from dy_wake.sites.turbulence_fields import MannTurbulenceField
from dy_wake.utils.test_utils import tfp

if __name__ == '__main__':
    tf = MannTurbulenceField.from_hipersim(Nx=256, Ny=8, Nz=8)
    tf.save(tfp + 'mann_turb')

    tf = MannTurbulenceField.from_hipersim(Nx=1024, Ny=128, Nz=32, dx=3.2, dy=3.2, dz=3.2)
    tf.save(tfp + 'mann_turb')
