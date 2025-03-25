import matplotlib.pyplot as plt
import numpy as np
from dynamiks.sites.turbulence_fields import RandomTurbulence, MannTurbulenceField, TurbulenceField
import pytest
from numpy import newaxis as na
from dynamiks.utils.test_utils import npt, tfp, DefaultDWMFlowSimulation
import os
from dynamiks.sites._site import TurbulenceFieldSite
from dynamiks.views import GridSlice3D, Points, XYView, YZView, XView
from py_wake.utils.grid_interpolator import GridInterpolator
from pathlib import Path
from hipersim import Bounds
import xarray as xr
from dynamiks.utils.data_dumper import DataDumper
import warnings


def test_random_turbulence_field():
    # Check mean and std of mann
    turb = RandomTurbulence(ws=10, ti=.08)
    uvw = turb([0, 0, 0, 0], y=[0, 0, 0, 0], z=[0, 10, 20, 30])

    npt.assert_array_almost_equal(uvw, [[-1.13906, 1.010983, -0.696529, -0.207339],
                                        [-0.04822, -0.474166, -0.875387, 0.415291],
                                        [0.144423, -0.781145, 0.938964, 0.387399]])
    x = np.zeros(10000)
    uvw = turb(x, x, x)
    npt.assert_array_almost_equal(np.mean(uvw, 1), [0, 0, 0], 2)
    npt.assert_array_almost_equal(np.std(uvw, 1), [.8, .64, .4], 2)


def test_turbulence_field_generate():

    tf = MannTurbulenceField.generate(L=29.4, Nxyz=(256, 8, 8))

    # save for reference test
    # tf.save(tfp + 'mann_turb')

    tf_ref = MannTurbulenceField.from_netcdf(
        tfp + 'mann_turb/hipersim_mann_l29.4_ae1.0000_g3.9_h0_256x8x8_1.000x1.00x1.00_s0001.nc')
    x = np.linspace(tf.x[0], tf.x[-1])

    if 0:
        u = tf(x=x, y=np.full_like(x, 5), z=np.full_like(x, 3.5))[0]
        plt.plot(x, u, '.-')
        plt.plot(x, tf_ref(x=x, y=np.full_like(x, 5), z=np.full_like(x, 3.5))[0])
        tf_ref.dataArray.interp(x=x, y=5, z=3.5).sel(uvw='u').squeeze().plot()
        plt.show()

    npt.assert_array_almost_equal(tf(x=x, y=np.full_like(x, 5), z=np.full_like(x, 3.5), time=0),
                                  tf_ref.to_xarray().interp(x=x, y=5, z=3.5))
    f = Path(tfp + 'tmp.nc')
    f.unlink(missing_ok=True)
    tf.to_netcdf(filename=f)
    tf_saved = MannTurbulenceField.from_netcdf(f)
    assert tf.to_xarray().equals(tf_saved.to_xarray())


def get_linear_turbulence(Nxyz, dxyz):
    Nx, Ny, Nz = Nxyz
    u = np.arange(Nx)[:, na, na] * np.ones((Nxyz))
    v = np.arange(Ny)[na, :, na] * np.ones((Nxyz))
    w = np.arange(Nz)[na, na, :] * np.ones((Nxyz))

    return MannTurbulenceField(uvw=np.array([u, v, w]), Nxyz=Nxyz, dxyz=dxyz,
                               alphaepsilon=1, L=1, Gamma=1, seed=-1)


@pytest.mark.parametrize('dxyz', [(1, 1, 1), (2, 4, 6)])
def test_interpolation(dxyz):
    dx, dy, dz = dxyz
    turb_field = get_linear_turbulence((16, 8, 4), dxyz)

    x, y, z = np.array([[3.1, 4.2, 2.3],
                        [4.4, 5.5, 2.6]]).T
    npt.assert_array_almost_equal(turb_field(x * dx, y * dy, z * dz, time=0), [x, y, z])


def test_from_hawc2():
    dx, dy, dz = dxyz = (2, 4, 6)
    ref = get_linear_turbulence((16, 8, 4), dxyz)
    ref.to_hawc2(tfp, 'tmp')
    filenames = [os.path.join(tfp + f"tmp{uvw}.turb") for uvw in 'uvw']
    turb_field = MannTurbulenceField.from_hawc2(filenames, Nxyz=ref.Nxyz, dxyz=dxyz,
                                                alphaepsilon=1, L=1, Gamma=1, seed=-1)
    attrs = [k for k in dir(turb_field)
             if isinstance(getattr(turb_field, k), (int, float, np.integer, tuple, str, list, np.ndarray))]
    for k in attrs:
        if k == 'time_offset':
            assert getattr(turb_field, k) == getattr(ref, k)
        else:
            npt.assert_array_equal(getattr(turb_field, k), getattr(ref, k))


def test_get_slices():
    fs = DefaultDWMFlowSimulation()
    site = fs.site
    tf = site.turbulenceField

    y_slice = tf.get_slice(0, 1, 0)
    z_slice = tf.get_slice(70, 2, 0)
    for t in [0, 30]:
        site.time = t
        for x in [-3000, 0, 1000]:
            ref = site.get_windspeed(Points(x, 0, 70))
            grid = GridSlice3D(
                tf.get_slice(x, 0, site.time), y_slice, z_slice,
                axes=tf.get_axes(site.time))
            uvw_g = site.get_windspeed(grid)

            uvw = GridInterpolator(list(grid), np.moveaxis(uvw_g, 0, -1))((x, 0, 70)).T
            npt.assert_array_almost_equal(ref, uvw)


def test_get_coordinates():
    fs = DefaultDWMFlowSimulation()
    site = fs.site
    tf = site.turbulenceField
    for y in [0, 100, -100, -200]:
        y_grid = tf.get_coordinates(tf.get_slice(y, 1, 0), 1, 0)[0]
        y_slice = tf.get_slice(y_grid, 1, 0)
        assert y_grid == tf.get_coordinates(y_slice, 1, 0)[0]

    npt.assert_array_almost_equal(tf.get_coordinates(slice(None), 2, 0), tf.get_axes(0)[2])


def test_mirror_repeat_error():
    fs = DefaultDWMFlowSimulation()
    fs.site.turbulenceField.bounds_xyz = [Bounds.Repeat, Bounds.Mirror, Bounds.Mirror]

    view1 = XYView(z=70, x=np.linspace(-200, 800), y=np.linspace(-500, 500, 500), adaptive=True)
    view2 = XYView(z=71.2, x=np.round(np.arange(-202.4, 800, 19.2), 10),
                   y=np.round(np.arange(-500, 500, 3.2), 10), adaptive=False)
    if 0:
        axes = plt.subplots(3, 1)[1]
        plt.sca(axes[0])
        fs.show(view=view1, block=False)
        plt.sca(axes[1])
        fs.show(view=view2, block=False)
        plt.sca(axes[2])

        c = plt.contourf(*view1.XY(), (fs.get_windspeed(view2, include_wakes=True)[0]
                                       - fs.get_windspeed(view1, include_wakes=True)[0]).T)
        plt.colorbar(c)
        plt.axis('scaled')

        plt.show()

    npt.assert_array_almost_equal(fs.get_windspeed(view1, include_wakes=True),
                                  fs.get_windspeed(view2, include_wakes=True))
    fs.site.turbulenceField.bounds_xyz = [Bounds.Repeat, Bounds.Error, Bounds.Mirror]
    with pytest.raises(AssertionError, match='Trying to access turbulence outside limits on axis y which has Bounds.Error'):
        fs.get_windspeed(view1, include_wakes=True)


def test_precursor():

    da = xr.load_dataarray(tfp + "precursor.nc").rename(vel='uvw')
    advection_speed = da.sel(uvw='u').mean(('y', 't')).interp(z=100).item()
    dt, dy, dz = [np.diff(v[:2])[0] for v in [da.t, da.y, da.z]]
    dx = dt * advection_speed

    site = TurbulenceFieldSite(ws=0, turbulenceField=TurbulenceField(da.values[:, ::-1],
                                                                     Nxyz=da.shape[1:], dxyz=[dx, dy, dz],
                                                                     bounds=[Bounds.Warning, Bounds.Error, Bounds.Error]),
                               turbulence_offset=(-dx * (da.shape[1] - 1), 0, 0),
                               turbulence_transport_speed=advection_speed)

    def dump_precursor(fs):
        return fs.get_windspeed(YZView(x=0, y=da.y, z=da.z, adaptive=True), include_wakes=False)

    data_dumper = DataDumper(dump_precursor, coords={'uvw': ['u', 'v', 'w'], 'y': da.y.values, 'z': da.z.values})
    with warnings.catch_warnings(action='ignore'):
        fs = DefaultDWMFlowSimulation(y=[500], site=site, step_handlers=[data_dumper])
    with pytest.warns(UserWarning, match='Trying to access turbulence outside limits on axis x which has Bounds.Error. Using values at box edge'):
        fs.get_windspeed(XView(y=0, z=70, x=np.arange(-10, 10, 2) * 1000))[0]
    data_dumper(fs)
    with warnings.catch_warnings(action='ignore'):
        fs.run(600)
    dumped = data_dumper.to_xarray()
    if 0:
        axes = plt.subplots(3, 3)[1]
        for i, uvw in enumerate('uvw'):
            da.isel(y=10).sel(uvw=uvw).plot(x='t', ax=axes[0, i])
            dumped.isel(y=10).sel(uvw=uvw).plot(x='time', ax=axes[1, i])
            diff = da.isel(y=10).sel(uvw=uvw) - dumped.isel(y=10).sel(uvw=uvw).interp(time=da.t)
            diff.plot(x='t', ax=axes[2, i])
        plt.tight_layout()
        plt.show()
    npt.assert_array_almost_equal(da, dumped.interp(time=da.t).transpose('uvw', 't', 'y', 'z'))


def test_precursor_negative_dx():

    da = xr.load_dataarray(tfp + "precursor.nc").rename(vel='uvw')
    advection_speed = da.sel(uvw='u').mean(('y', 't')).interp(z=100).item()
    dt, dy, dz = [np.diff(v[:2])[0] for v in [da.t, da.y, da.z]]
    dx = -dt * advection_speed

    site = TurbulenceFieldSite(ws=0, turbulenceField=TurbulenceField(da.values, Nxyz=da.shape[1:], dxyz=[dx, dy, dz],
                                                                     bounds=[Bounds.Repeat, Bounds.Error, Bounds.Error]),
                               turbulence_transport_speed=advection_speed)

    def dump_precursor(fs):
        return fs.get_windspeed(YZView(x=0, y=da.y, z=da.z, adaptive=True), include_wakes=False)

    data_dumper = DataDumper(dump_precursor, coords={'uvw': ['u', 'v', 'w'], 'y': da.y.values, 'z': da.z.values})
    fs = DefaultDWMFlowSimulation(y=[500], site=site, step_handlers=[data_dumper])
    data_dumper(fs)
    fs.run(600)
    dumped = data_dumper.to_xarray()
    if 0:
        axes = plt.subplots(3, 3)[1]
        for i, uvw in enumerate('uvw'):
            da.isel(y=10).sel(uvw=uvw).plot(x='t', ax=axes[0, i])
            dumped.isel(y=10).sel(uvw=uvw).plot(x='time', ax=axes[1, i])
            diff = da.isel(y=10).sel(uvw=uvw) - dumped.isel(y=10).sel(uvw=uvw).interp(time=da.t)
            diff.plot(x='t', ax=axes[2, i])
        plt.tight_layout()
        plt.show()
    npt.assert_array_almost_equal(da, dumped.interp(time=da.t).transpose('uvw', 't', 'y', 'z'))
