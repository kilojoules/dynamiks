from dy_wake.wind_turbines.pywake_windturbines import PyWakeWindTurbines
from py_wake.examples.data.hornsrev1 import V80
from dy_wake.utils.test_utils import npt


def test1():
    wt = PyWakeWindTurbines(x=[50], y=[100], windTurbine=V80())
    npt.assert_array_equal(wt.position, [[50], [100], [70]])
    npt.assert_array_equal(wt[0].position, [50, 100, 70])
    assert wt[0].inductionModel.__class__.__name__ == 'InductionMatch'
