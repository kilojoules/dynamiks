from dynamiks.utils.data_dumper import DataDumper
import matplotlib.pyplot as plt
from py_wake.utils.plotting import setup_plot
from dynamiks.utils.test_utils import npt, DefaultDWMFlowSimulation
from dynamiks.views import Grid3D
import xarray as xr
import numpy as np
import pytest
from dynamiks.dwm.added_turbulence_models import AutoScalingIsotropicMannTurbulence
import time


def test_windspeed_and_production():
    ws_dumper = DataDumper(data_dumper_function=lambda fs:
                           [[fs.windTurbines.rotor_avg_windspeed(idx=wt, include_wakes=wakes)[0]
                             for wakes in [False, True]] for wt in [0, 1, 2]],
                           coords={'wt': [0, 1, 2], 'wakes': [False, True]})

    power_dumper = DataDumper(data_dumper_function=lambda fs: [[fs.windTurbines.power(wt, wakes)
                                                                for wakes in [False, True]] for wt in [0, 1, 2]],
                              coords={'wt': [0, 1, 2], 'wakes': [False, True]})

    def sleep_step_handler(fs):
        time.sleep(0.1)

    step_handlers = [ws_dumper, power_dumper, sleep_step_handler]

    fs = DefaultDWMFlowSimulation(x=[-5 * 80, 0, 80 * 5], y=[0, 0, 0], site='mann', step_handlers=step_handlers,
                                  addedTurbulenceModel=None)

    fs.step_handler_time = {}
    fs.step()
    da = power_dumper.to_xarray()  # test to_xarray with only one time stamp
    assert da.shape == (1, 3, 2)
    # fs.visualize(100)

    fs.run(10)
    npt.assert_allclose(fs.step_handler_time[sleep_step_handler], fs.time * 0.1, atol=0.1)
    fs.step_handlers.remove(sleep_step_handler)

    fs.run(101)
    fs.step()
    ws = ws_dumper.to_xarray()
    power = power_dumper.to_xarray() / 1000
    if 0:
        for t, da in [('ws', ws), ('Power', power)]:
            plt.figure()
            for wt in da.wt:
                c = plt.plot(da.sel(wt=wt, wakes=False), label=f'wt {wt.item()}')[0].get_color()
                plt.plot(da.sel(wt=wt, wakes=True), '--', color=c)
            setup_plot(title=t)
            plt.show()

    npt.assert_allclose((ws.sel(wakes=True) / ws.sel(wakes=False)).min('time'), [1., 0.680969, 0.674832], atol=0.001)
    npt.assert_allclose((ws.sel(wakes=True) / ws.sel(wakes=False))
                        [60:].max('time'), [1., 0.895993, 0.785886], atol=0.001)

    # wake_loss (max, min and mean)
    eff = power.sel(wakes=True) / power.sel(wakes=False)
    npt.assert_allclose(1 - eff.min('time'), [0., 0.698633, 0.691259], atol=0.001)
    npt.assert_allclose(1 - eff[60:].max('time'), [0., 0.207416, 0.471439], atol=0.002)
    npt.assert_allclose(1 - eff[60:].mean('time'), [0., 0.452347, 0.609398], atol=0.001)


def test_no_upstream_deficit():
    fs = DefaultDWMFlowSimulation(x=[0, 80 * 5], y=[0, 0], site='mann', addedTurbulenceModel=None)
    fs.run(10)
    ref_uvw = fs.get_windspeed(0, 0, 70, include_wakes=False, exclude_wake_from=[])
    npt.assert_array_equal(ref_uvw, fs.get_windspeed(0, 0, 70, include_wakes=True, exclude_wake_from=[0]))

    grid = Grid3D(x_slice=slice(749, 752), y_slice=slice(31, 33), z_slice=slice(15, 17),
                  axes=fs.site.turbulenceField.get_axes(fs.time))
    uvw = fs.get_windspeed_grid(grid, include_wakes=True, exclude_wake_from=[0])
    da = xr.DataArray(uvw, dims=['uvw', 'x', 'y', 'z'],
                      coords={'uvw': ['u', 'v', 'w'], 'x': grid.x, 'y': grid.y, 'z': grid.z})
    npt.assert_array_almost_equal(ref_uvw[:, 0], da.interp(x=0, y=0, z=70))


@pytest.mark.parametrize('addedTurbulenceModel', [None, AutoScalingIsotropicMannTurbulence()])
def test_windspeed_grid(addedTurbulenceModel):
    fs = DefaultDWMFlowSimulation(x=[0, 80 * 5], y=[0, 0], ti=0.05, site='mann',
                                  addedTurbulenceModel=addedTurbulenceModel)
    fs.run(100)
    for exclude_wake_from in [[], [0], [1], [0, 1]]:
        for x in [-200, 200, 700]:
            x_idx = np.searchsorted(fs.site.turbulenceField.get_axes(fs.time)[0], x)
            grid = Grid3D(x_slice=slice(x_idx - 2, x_idx + 2), y_slice=slice(30, 33), z_slice=slice(14, 17),
                          axes=fs.site.turbulenceField.get_axes(fs.time))
            uvw = fs.get_windspeed_grid(grid, include_wakes=True, exclude_wake_from=exclude_wake_from, xarray=True)
            xp, yp, zp = grid.x[0], grid.y[0], grid.z[0]
            ref_uvw = fs.get_windspeed(xp, yp, zp, include_wakes=True, exclude_wake_from=exclude_wake_from)
            npt.assert_array_almost_equal(ref_uvw[:, 0], uvw.interp(x=xp, y=yp, z=zp))


@pytest.mark.parametrize('wd,ref_xy', [(270, [(0, 200, 0, -200), (0, 0, 100, -100)]),
                                       (0, [(0, 0, -100, 100), (0, 200, 0, -200)]),
                                       (240, [(0, 2 * 86.60, 50, -223.21), (0, -2 * 50, 86.60, 13.4)])])
def test_wind_direction(wd, ref_xy):
    fs = DefaultDWMFlowSimulation(x=[0, 200, 0, -200], y=[0, 0, 100, -100], wd=wd)
    npt.assert_array_almost_equal(fs.rotor_positions[:2, :], ref_xy, 2)
