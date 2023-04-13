import pytest

from dy_wake.sites._site import TurbulenceFieldSite, Site
from dy_wake.sites.turbulence_fields import TurbulenceField, RandomTurbulence, MannTurbulenceField
from dy_wake.utils.test_utils import npt, tfp, DefaultDWMFlowSimulation
from dy_wake.views import XYView, YZView
from dy_wake.visualizers.flow_visualizers import Flow2DVisualizer
import matplotlib.pyplot as plt
import numpy as np


def test_site():
    ti = 0.08
    site = TurbulenceFieldSite(ws=10, ti=ti, turbulenceField=RandomTurbulence(ws=10, ti=ti))
    uvw = site.get_windspeed(x=[0, 0, 0, 0], y=[0, 0, 0, 0], z=[0, 10, 20, 30])

    npt.assert_array_almost_equal(uvw, [[8.86094, 11.010983, 9.303471, 9.792661],
                                        [-0.04822, -0.474166, -0.875387, 0.415291],
                                        [0.144423, -0.781145, 0.938964, 0.387399]])
    x = np.zeros(10000)
    uvw = site.get_windspeed(x, x, x)
    npt.assert_array_almost_equal(np.mean(uvw, 1), [10, 0, 0], 2)
    npt.assert_array_almost_equal(np.std(uvw, 1), [.8, .64, .4], 2)


def test_turbulenceFieldSite():
    ws = 8
    tf = MannTurbulenceField.from_netcdf(tfp + 'mann_turb/hipersim_mann_l29.4_ae1.0000_g3.9_h0_256x8x8_1.000x1.00x1.00_s0001.nc',
                                         transport_speed=ws, offset=[0, 0, 0])
    site = TurbulenceFieldSite(ws=ws, ti=0.1, turbulenceField=tf)

    time = -np.arange(0, 25, .1)
    u = [site.get_windspeed(0, 5, 3.5, t)[0][0] for t in time]

    x = -time * ws
    u_ref = tf.dataArray.sel(uvw='u').interp(x=x, y=5, z=3.5) + ws
    if 0:
        plt.plot(time, u)
        plt.plot(time, u_ref, ':')
        plt.show()
    npt.assert_array_almost_equal(u, u_ref)
    da = tf.dataArray
    u, v, w = site.get_windspeed_grid(YZView(x=0, y_min=da.y.min(), y_max=da.y.max(), dy=da.y[1] - da.y[0],
                                             z_min=da.z.min(), z_max=da.z.max(), dz=da.z[1] - da.z[0], adaptive=False))
    npt.assert_array_equal(da.sel(x=0, uvw='u').values + ws, u.squeeze())
    npt.assert_array_equal(da.sel(x=0, uvw='v').values, v.squeeze())
    npt.assert_array_equal(da.sel(x=0, uvw='w').values, w.squeeze())

    u, v, w = site.get_windspeed_grid(YZView(x=0, adaptive=True))
    npt.assert_array_equal(da.sel(x=0, uvw='u').values + ws, u.squeeze())
    npt.assert_array_equal(da.sel(x=0, uvw='v').values, v.squeeze())
    npt.assert_array_equal(da.sel(x=0, uvw='w').values, w.squeeze())


def test_adaptive_incompatibility():
    fs = DefaultDWMFlowSimulation(site='random')

    with pytest.raises(TypeError, match='Grid undefined. Please specify the grid explicitly when instantiating XYView'):
        Flow2DVisualizer(XYView(z=70))(fs)

    with pytest.raises(TypeError, match='Grid undefined. Please specify the grid explicitly when instantiating XYView or set adaptive to True'):
        Flow2DVisualizer(XYView(z=70, adaptive=False))(fs)

    fs.site.turbulenceField.x = np.arange(10)
    with pytest.raises(TypeError, match='Grid undefined. Please specify the grid explicitly or set adaptive to True when instantiating XYView'):
        Flow2DVisualizer(XYView(z=70))(fs)

    fs.site.turbulenceField.y = np.arange(10)
    fs.site.turbulenceField.z = np.arange(10)
    with pytest.raises(TypeError, match='Grid undefined. Please specify the grid explicitly when instantiating XYView or set adaptive to True'):
        Flow2DVisualizer(XYView(z=70, adaptive=False))(fs)
