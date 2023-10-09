from dy_wake.utils.test_utils import DefaultDWMFlowSimulation, npt
from dy_wake.dwm.particle_speed_models import ParticleSpeedModel
import numpy as np


def test_update_initial_speed():
    class MyPSM(ParticleSpeedModel):
        def initial_speed(self, windTurbine=None):
            return np.array([5])

    psm = MyPSM(update_initial_speed=False)
    fs = DefaultDWMFlowSimulation(particleSpeedModel=psm, dt=0.01, d_particle=.1)
    fs.step()
    while fs.particle_positions_xyz[0, 0, -1] == 0:
        fs.step()  # run until new particle is emitted

    npt.assert_allclose(fs.particle_velocity_uvw[0, 0, -1], 5, atol=0.03)
