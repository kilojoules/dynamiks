import os
import numpy
import dy_wake
from py_wake.deficit_models.gaussian import NiayifarGaussianDeficit
from py_wake.examples.data.hornsrev1 import V80
from dy_wake.dwm.flow_simulation import DWMFlowSimulation
from dy_wake.dwm.particle_deficit_profiles.pywake_deficit_wrapper import PyWakeDeficitGenerator
from dy_wake.sites._site import TurbulenceFieldSite
from dy_wake.sites.turbulence_fields import RandomTurbulence, MannTurbulenceField
from dy_wake.wind_turbines.pywake_windturbines import PyWakeWindTurbines
from dy_wake.dwm.particle_motion_models import ParticleMotionModel


tfp = os.path.abspath(os.path.dirname(dy_wake.__file__).replace("\\", "/") + '/../tests/test_files') + "/"
npt = numpy.testing


class DefaultDWMFlowSimulation(DWMFlowSimulation):
    def __init__(self, x=[0], y=[0], z=0, ws=10, ti=.1, site='mann', windTurbines=None,
                 wakeDeficitModel=None, addedTurbulenceModel=None, dt=1, fc=.1, d_particle=2, n_particles=10, step_handlers=[],
                 ParticleMotionModel=ParticleMotionModel()):

        if site == 'random':
            site = TurbulenceFieldSite(ws=10, ti=ti, turbulenceField=RandomTurbulence(ti=ti, ws=ws))
        elif site == 'mann':
            turbfield = MannTurbulenceField.from_netcdf(
                tfp + "mann_turb/hipersim_mann_l29.4_ae1.0000_g3.9_h0_1024x128x32_3.200x3.20x3.20_s0001.nc",
                transport_speed=ws, offset=(-2500, -100, 20))
            turbfield.scale_TI(ti=ti, U=ws)
            site = TurbulenceFieldSite(ws=ws, ti=ti, turbulenceField=turbfield)
        elif site == 'uniform':
            site = TurbulenceFieldSite(ws=10, ti=ti, turbulenceField=RandomTurbulence(ti=0, ws=ws))
        windTurbines = windTurbines or PyWakeWindTurbines(x=x, y=y, z=z, windTurbine=V80())
        wakeDeficitModel = wakeDeficitModel or PyWakeDeficitGenerator(
            deficitModel=NiayifarGaussianDeficit(use_effective_ws=True))

        DWMFlowSimulation.__init__(self, site, windTurbines, wakeDeficitModel, dt, fc, d_particle=d_particle,
                                   n_particles=n_particles, step_handlers=step_handlers,
                                   addedTurbulenceModel=addedTurbulenceModel,
                                   particleMotionModel=ParticleMotionModel)
