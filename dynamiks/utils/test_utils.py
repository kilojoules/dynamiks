import os
import numpy
import dynamiks
from py_wake.deficit_models.gaussian import NiayifarGaussianDeficit
from py_wake.examples.data.hornsrev1 import V80
from dynamiks.dwm.dwm_flow_simulation import DWMFlowSimulation
from dynamiks.dwm.particle_deficit_profiles.pywake_deficit_wrapper import PyWakeDeficitGenerator
from dynamiks.sites._site import TurbulenceFieldSite, UniformSite
from dynamiks.sites.turbulence_fields import RandomTurbulence, MannTurbulenceField
from dynamiks.wind_turbines.pywake_windturbines import PyWakeWindTurbines
from dynamiks.dwm.particle_motion_models import ParticleMotionModel
from dynamiks.dwm.particles_model import WindTurbinesParticles
from dynamiks.sites.mean_wind import MeanWind
from py_wake.rotor_avg_models.rotor_avg_model import CGIRotorAvg


tfp = os.path.abspath(os.path.dirname(dynamiks.__file__).replace("\\", "/") + '/../tests/test_files') + "/"
if not os.path.exists(tfp):  # pragma: no cover
    # on binder, the tests folder is some levels up relative to the notebook
    for i in range(4):
        f = "../" * i + "tests/test_files/"
        if os.path.exists(f + "mann_turb"):
            tfp = f
            break
npt = numpy.testing


def DemoWindTurbines(x=[0], y=[0], z=0, windTurbine=V80(), rotorAvgModel=None):
    return PyWakeWindTurbines(x=x, y=y, z=z, windTurbine=windTurbine, rotorAvgModel=rotorAvgModel)


def DemoSite(ws, ti):
    turbfield = MannTurbulenceField.from_netcdf(
        tfp + "mann_turb/hipersim_mann_l29.4_ae1.0000_g3.9_h0_1024x128x32_3.200x3.20x3.20_s0001.nc",
    )
    if isinstance(ws, MeanWind):
        _ws = ws.ws
    else:
        _ws = ws
    turbfield.scale_TI(TI=ti, U=_ws)
    return TurbulenceFieldSite(ws=ws, turbulenceField=turbfield, turbulence_offset=(-2500, -100, 20))


class DefaultDWMFlowSimulation(DWMFlowSimulation):
    def __init__(self, x=[0], y=[0], z=0, ws=10, ti=.1, wind_direction=270, site='mann', windTurbines=None,
                 wakeDeficitModel=None, addedTurbulenceModel=None, dt=1, fc=.1, d_particle=2, n_particles=10, step_handlers=[],
                 particleMotionModel=None, windTurbineParticles_cls=WindTurbinesParticles):

        if site == 'random':
            site = TurbulenceFieldSite(ws=10, turbulenceField=RandomTurbulence(ti=ti, ws=ws))
        elif site == 'mann':
            site = DemoSite(ws, ti)
        elif site == 'uniform':
            site = UniformSite(ws=ws, ti=ti)

        windTurbines = windTurbines or DemoWindTurbines(x=x, y=y, z=z)
        wakeDeficitModel = wakeDeficitModel or PyWakeDeficitGenerator(
            deficitModel=NiayifarGaussianDeficit(use_effective_ws=True), scale_with_freestream=False)
        particleMotionModel = particleMotionModel or ParticleMotionModel(temporal_filter=fc)

        DWMFlowSimulation.__init__(self, site=site, windTurbines=windTurbines, dt=dt, wind_direction=wind_direction,
                                   step_handlers=step_handlers,
                                   n_particles=n_particles, d_particle=d_particle,
                                   particleDeficitGenerator=wakeDeficitModel,
                                   particleMotionModel=particleMotionModel,
                                   addedTurbulenceModel=addedTurbulenceModel,
                                   windTurbinesParticles=windTurbineParticles_cls,
                                   )
