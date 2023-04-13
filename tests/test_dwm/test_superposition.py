from dy_wake.dwm.flow_simulation import DWMFlowSimulation
from dy_wake.dwm.particle_deficit_profiles.pywake_deficit_wrapper import PyWakeDeficitGenerator
from dy_wake.sites._site import TurbulenceFieldSite
from dy_wake.sites.turbulence_fields import RandomTurbulence
from dy_wake.wind_turbines.pywake_windturbines import PyWakeWindTurbines
from py_wake.deficit_models.noj import NOJDeficit
from py_wake.tests.test_deficit_models.test_noj import NibeA0
import matplotlib.pyplot as plt
import numpy as np
from dy_wake.dwm.step_handlers.data_dumper import DataDumper
from py_wake.deficit_models.utils import ct2a_mom1d
from dy_wake.utils.test_utils import npt


def test_superposition():
    plot = 0
    ti = 0
    ws = 8.1
    site = TurbulenceFieldSite(ws=ws, ti=ti, turbulenceField=RandomTurbulence(ti=ti, ws=ws))

    windTurbines = PyWakeWindTurbines(x=[0, 40, 100], y=[0, 0, 0], windTurbine=NibeA0(), type=[0, 0, 1])
    wakeDeficitModel = PyWakeDeficitGenerator(u0=ws, deficitModel=NOJDeficit(ct2a=ct2a_mom1d, rotorAvgModel=None),
                                              scale_with_freestream=True)
    data_dumper = DataDumper(lambda fs: fs.get_windspeed(x=100, y=0, z=50, include_wakes=True)[0])

    step_handlers = [data_dumper]

    fs = DWMFlowSimulation(site, windTurbines, wakeDeficitModel, dt=.1, fc=.1, d_particle=.1,
                           n_particles=30, step_handlers=step_handlers)
    # fs.visualize(view=XYView(z=50, x=np.linspace(-50, 150, 100), y=np.linspace(-50, 50, 100), adaptive=False))
    fs.run(150)
    if 0:
        plt.figure()
        data_dumper.to_xarray().plot()
        plt.show()

    sum_func = np.sum
    d02 = 8.1 - 5.7
    d12 = 8.1 - 4.90473373
    npt.assert_allclose(data_dumper.data[-1], 8.1 - sum_func([d02, d12]), rtol=0.001)
