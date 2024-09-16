from h2lib_tests import tfp as h2_tfp
import pytest

from dynamiks.wind_turbines.pywake_windturbines import PyWakeWindTurbines
from py_wake.examples.data.hornsrev1 import V80
from py_wake.wind_turbines._wind_turbines import WindTurbines
from py_wake.wind_turbines.generic_wind_turbines import GenericWindTurbine
from dynamiks.utils.test_utils import tfp, DefaultDWMFlowSimulation, npt
from dynamiks.wind_turbines.hawc2_windturbine import HAWC2WindTurbines, HAWC2WindTurbinesDummy

import numpy as np
from py_wake.examples.data.dtu10mw._dtu10mw import DTU10MW
from dynamiks.views import XYView, MultiView, XZView, YZView
import matplotlib.pyplot as plt

fn = [h2_tfp + 'DTU_10_MW/htc/DTU_10MW_RWT.htc']
x, y = [50, 500, 1000], [100, 0, -100]


@pytest.mark.parametrize('windTurbines', [
    lambda: PyWakeWindTurbines(x=x, y=y, windTurbine=[
        V80(), GenericWindTurbine(name='G100', diameter=100, hub_height=80, power_norm=2300)]),
    lambda:HAWC2WindTurbines(x=x, y=y, htc_filename_lst=fn, types=[0], suppress_output=True),
    lambda: HAWC2WindTurbinesDummy(x=x, y=y, htc_filename_lst=fn, types=[0], suppress_output=True)])
def test_dims_and_plot(windTurbines):
    try:
        windTurbines = windTurbines()
        fs = DefaultDWMFlowSimulation(windTurbines=windTurbines)

        for _ in range(2):
            for N, wts in [(3, windTurbines), (1, windTurbines[:1]), (1, windTurbines[0])]:
                assert wts.diameter().shape == (N,)
                assert wts.hub_height().shape == (N,)
                assert wts.yaw_tilt().shape == (2, N)
                assert wts.ct().shape == (N,)
                assert wts.power().shape == (N,)
                assert wts.rotor_avg_induction().shape == (N,)
                assert np.shape(wts.axisymetric_induction(r=np.linspace(0, 1, 5))) == (5, N)
            fs.step()
        axes = plt.subplots(3, 1)[1]
        fs.show(view=MultiView([XYView(z=None, x=np.linspace(-100, 1100), y=np.linspace(-200, 200), ax=axes[0]),
                                XZView(z=np.linspace(0, 200), x=np.linspace(-100, 1100), y=0, ax=axes[1]),
                                YZView(z=np.linspace(0, 200), x=0, y=np.linspace(-200, 200), ax=axes[2]),
                                ]), block=False)
    finally:
        try:
            windTurbines.h2.close()
        except BaseException:
            pass


def test_sensor_setter():
    fs = DefaultDWMFlowSimulation(x=[0, 400], y=[0, 0])
    wt = fs.windTurbines
    wt.sensors.yaw = 30
    npt.assert_array_equal(wt.sensors.yaw, (30, 30))
    wt.sensors.yaw = 10, 20
    npt.assert_array_equal(wt.sensors.yaw, (10, 20))
    with pytest.raises(Exception, match="The 'wind_speed' sensor has no setter"):
        wt.sensors.wind_speed = 10

    with pytest.raises(ValueError, match="'yaw' is already a sensor name. Please use another name"):
        wt.add_sensor('yaw', lambda wt: wt.yaw)

    with pytest.raises(ValueError, match="Space not allowed in sensor name \('sensor with space'\)"):
        wt.add_sensor('sensor with space', lambda wt: wt.yaw)
