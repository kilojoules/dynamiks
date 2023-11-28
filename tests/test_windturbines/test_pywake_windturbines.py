from dynamiks.wind_turbines.pywake_windturbines import PyWakeWindTurbines
from py_wake.examples.data.hornsrev1 import V80
from dynamiks.utils.test_utils import npt
from py_wake.wind_turbines._wind_turbines import WindTurbines
from py_wake.wind_turbines.generic_wind_turbines import GenericWindTurbine
import matplotlib.pyplot as plt


def test_windturbines():
    wt_lst = WindTurbines.from_WindTurbine_lst([V80(), GenericWindTurbine(name='G100', diameter=100,
                                                                          hub_height=80, power_norm=2300)])
    wt = PyWakeWindTurbines(x=[50, 500, 1000], y=[100, 0, -100],
                            windTurbine=wt_lst, types=[0, 1, 0])
    npt.assert_array_equal(wt.rotor_position, [[50, 500, 1000],
                                               [100, 0, -100],
                                               [70, 80, 70]])
    npt.assert_array_equal(wt[0].rotor_position, [50, 100, 70])
    assert wt[0].inductionModel.__class__.__name__ == 'InductionMatch'

    npt.assert_array_equal(wt.diameter(), [80, 100, 80])
    assert wt[1].diameter() == 100
    npt.assert_array_equal(wt.hub_height(), [70, 80, 70])
    assert wt[2].hub_height() == 70


def test_plot_windturbines():
    wt_lst = WindTurbines.from_WindTurbine_lst([V80(), GenericWindTurbine(name='G100', diameter=100,
                                                                          hub_height=80, power_norm=2300)])
    wt = PyWakeWindTurbines(x=[50, 500, 1000], y=[100, 0, -100],
                            windTurbine=wt_lst, types=[0, 1, 0])
    axes = plt.subplots(3, 1)[1]
    wt.plot_xy(270, axes[0])
    wt.plot_xz(270, axes[1])
    wt.plot_yz(270, axes[2])
    if 0:
        plt.show()


def test_yaw_tilt():
    wt = PyWakeWindTurbines(x=[50, 500, 1000], y=[100, 0, -100],
                            windTurbine=V80())
    wt.yaw = [10, 20, 30]
    wt.tilt = [1, 2, 3]
    npt.assert_array_equal(wt.yaw_tilt(), [[10., 20., 30.], [1., 2., 3.]])
    npt.assert_array_equal(wt[0].yaw_tilt(), [[10.], [1.]])
    npt.assert_array_equal(wt[1:].yaw_tilt(), [[20., 30.], [2., 3.]])


if __name__ == '__main__':
    test_windturbines()
