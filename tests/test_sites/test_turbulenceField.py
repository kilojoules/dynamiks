import matplotlib.pyplot as plt
import numpy as np
from dy_wake.sites.turbulence_fields import RandomTurbulence, TurbulenceField, MannTurbulenceField
import pytest
from numpy import newaxis as na
from dy_wake.utils.test_utils import npt, tfp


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


def test_turbulence_field_from_hipersim():
    tf = MannTurbulenceField.from_hipersim(transport_speed=10, offset=(0, 0, 0), Nx=256, Ny=8, Nz=8)

    # save for reference test
    # tf.save(tfp + 'mann_turb')

    tf_ref = MannTurbulenceField.from_netcdf(
        tfp + 'mann_turb/hipersim_mann_l29.4_ae1.0000_g3.9_h0_256x8x8_1.000x1.00x1.00_s0001.nc',
        transport_speed=10, offset=(0, 0, 0))
    x = np.linspace(tf.x[0], tf.x[-1])

    if 0:
        u = tf(x=x, y=np.full_like(x, 5), z=np.full_like(x, 3.5))[0]
        plt.plot(x, u, '.-')
        plt.plot(x, tf_ref(x=x, y=np.full_like(x, 5), z=np.full_like(x, 3.5))[0])
        tf_ref.dataArray.interp(x=x, y=5, z=3.5).sel(uvw='u').squeeze().plot()
        plt.show()

    npt.assert_array_almost_equal(tf(x=x, y=np.full_like(x, 5), z=np.full_like(x, 3.5), time=0),
                                  tf_ref.dataArray.interp(x=x, y=5, z=3.5))

    tf.save(folder=tfp, name='tmp.nc')
    tf_saved = MannTurbulenceField.from_netcdf(tfp + 'tmp.nc', transport_speed=10, offset=(0, 0, 0))
    assert tf.dataArray.equals(tf_saved.dataArray)


@pytest.mark.parametrize('dx,dy,dz', [(1, 1, 1), (2, 4, 6)])
def test_interpolation(dx, dy, dz):
    Nx, Ny, Nz = (16, 8, 4)
    u = np.arange(16)[:, na, na] * np.ones((Nx, Ny, Nz))
    v = np.arange(8)[na, :, na] * np.ones((Nx, Ny, Nz))
    w = np.arange(4)[na, na, :] * np.ones((Nx, Ny, Nz))

    turb_field = TurbulenceField.from_args(u, v, w, Nx, Ny, Nz, dx, dy, dz)

    x, y, z = np.array([[3.1, 4.2, 2.3],
                        [4.4, 5.5, 2.6]]).T
    npt.assert_array_almost_equal(turb_field(x * dx, y * dy, z * dz), [x, y, z])


# def test_scale():
#     tf = MannTurbulenceField.from_netcdf(
#         tfp + 'mann_turb/hipersim_mann_l29.4_ae1.0000_g3.9_h0_256x8x8_1.000x1.00x1.00_s0001.nc')

# def test_mirror():
#     def mirror(x, x_upper):
#         return x_upper - np.abs(x % (x_upper * 2) - x_upper)
#
#     def repeat(x, x_upper):
#         return x % (x_upper)
#
#     x = np.arange(-12, 12, .5)
#     y = mirror(x, 4)
#
#     plt.plot(x, mirror(x, 4), '.-')
#     plt.plot(x, repeat(x, 4), '.-')
#     plt.show()
