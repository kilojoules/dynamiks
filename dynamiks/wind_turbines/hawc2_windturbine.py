import numpy as np
from h2lib._h2lib import MultiH2Lib, H2LibThread
from wetb.hawc2.htc_file import HTCFile
import os
from dynamiks.wind_turbines._windTurbines import WindTurbines
from numpy import newaxis as na
from dynamiks.views import Grid3D


def hawc2gl_to_uvw(xyz_gl, axis=0):
    xyz_gl = np.asarray(xyz_gl)
    return np.array([xyz_gl.take(1, axis), xyz_gl.take(0, axis), -xyz_gl.take(2, axis)])


def uvw_to_hawc2_gl(uvw, axis=0):
    return hawc2gl_to_uvw(uvw, axis)


class HAWC2WindTurbines(WindTurbines):
    def __init__(self, x, y, htc_filename_lst, types, case_name='', suppress_output=True):
        assert len(x) == len(y)
        WindTurbines.__init__(self, [os.path.basename(f) for f in htc_filename_lst], N=len(x))
        self.step_handlers.append(self.step)
        self.types = types = np.zeros(len(x), dtype=int) + types
        self.N = N = len(x)
        self.h2 = MultiH2Lib(N, suppress_output=suppress_output)
        htc_path_lst, model_path_lst = [], []
        for i, t in enumerate(types):
            htc = HTCFile(htc_filename_lst[t])
            htc.set_name(f'{os.path.splitext(os.path.basename(htc.filename ))[0]}_wt{i}', case_name)
            htc.save()
            model_path_lst.append(htc.modelpath)
            htc_path_lst.append(htc.filename)

        self.h2.read_input(htc_path_lst, model_path_lst)
        self.power_sensor = np.array(self.h2.add_sensor('aero power'))[:, 0]
        self.thrust_sensor = np.array(self.h2.add_sensor('aero thrust'))[:, 0]
        self.h2.init()
        z = np.zeros_like(x)
        self.position = np.array([x, y, z], dtype=float)

    @property
    def rotor_position(self):
        xyz = [np.atleast_1d(v) for v in np.transpose(self.h2.get_rotor_position())]
        return hawc2gl_to_uvw(xyz, axis=0) + self.position

    def hub_height(self, idx=slice(None)):
        return -np.atleast_2d(self.h2[idx].get_rotor_position())[:, 2]

    def diameter(self, idx=slice(None)):
        return np.atleast_1d(self.h2[idx].get_diameter())

    def step(self, fs):
        ""

    def __getitem__(self, slice):
        slice = np.atleast_1d(np.arange(self.N)[slice])
        if len(slice) == self.N:
            return self

        class HAWC2WindTurbinesSubset(self.__class__):
            def __init__(self):
                ""

        h2_subset = HAWC2WindTurbinesSubset()
        for n in set(dir(self)) - set(dir(h2_subset)):
            v = getattr(self, n)
            if hasattr(v, 'shape') and len(v.shape) > 0:
                if len(v.shape) == 2:
                    v_subset = v[:, slice]
                else:
                    v_subset = v[slice]
                setattr(h2_subset, n, v_subset)
            else:
                setattr(h2_subset, n, v)
        h2_subset.N = h2_subset.position.shape[1]
        h2_subset.h2 = self.h2[slice]

        return h2_subset

    def rotor_avg_windspeed(self, include_wakes, idx=slice(None)):
        if include_wakes and self.h2[0].get_time() > 0:
            return np.atleast_2d(self.h2[idx].get_rotor_avg_uvw()).T
        return WindTurbines.rotor_avg_windspeed(self, include_wakes, idx=idx)

    def ct(self, idx=slice(None)):
        # Tn = 1/2 rho ctn A (U cos theta)^2
        # ctx = ctn (cos theta)^2 = 2 Tn / (rho A U^2)
        T = np.array(self.h2[idx].get_sensor_values(self.thrust_sensor)) * 1000
        A = np.pi * (self.diameter()[idx] / 2)**2
        U = np.array(self.rotor_avg_windspeed(include_wakes=True, idx=idx))[0]
        ct_x = 2 * T / (1.225 * A * U**2)
        return ct_x

    def axisymetric_induction(self, r, idx=slice(None)):
        assert self.N == 1 or isinstance(idx, int)
        R = np.array(self.diameter(idx)) / 2
        a, h2_r = self.h2[idx].get_bem_grid()
        if h2_r[-1] == 0:
            self.h2[idx].step()
            return self.axisymetric_induction(r, idx)
        induc = self.h2[idx].get_induction_axisymmetric()
        induc[-1] = 0
        return np.interp(r, h2_r / R, induc)[..., na]

    def yaw_tilt(self, idx=slice(None)):
        return np.array(self.h2[idx].get_rotor_orientation())[:, :2].T.tolist()


class HAWC2FreeWindWindTurbines(HAWC2WindTurbines):
    def __init__(self, x, y, htc_filename_lst, types, site,
                 case_name='', windfield_update_interval=5, suppress_output=True):
        HAWC2WindTurbines.__init__(self, x, y, htc_filename_lst, types,
                                   case_name=case_name, suppress_output=suppress_output)
        self.init_windfield(site, update_interval=windfield_update_interval)

    def get_slice(self, ax, start, N):
        x0, dx = ax[0], ax[1] - ax[0]
        xi = int(np.floor((start - x0) / dx))

        if xi < 0 or xi + N > len(ax):
            # repeat box
            return np.arange(xi, xi + N)
        else:
            return slice(xi, xi + N)

    def init_windfield(self, site, update_interval=5):
        self.update_interval = update_interval
        Xs, Ys, Zs = site.turbulenceField.get_axes(0)
        dxyz = np.diff([Xs[:2], Ys[:2], Zs[:2]])
        D = self.diameter()
        # buffer size should be larger than rotor due to deflections and non-aligned grids
        Lx, Ly, Lz = (1.05 * D[na] + dxyz)
        Lz[:] = Zs[-1] - Zs[0]  # full box
        self.x_offset = update_interval * site.ws + Lx / 2
        Lx = update_interval * site.ws + Lx
        self.Nxyz = Nxyz = np.ceil(np.round([Lx, Ly, Lz] / dxyz + 1, 6)).astype(int)

        y, z = self.position[1:]
        yi = np.maximum(np.searchsorted(Ys, y - Ly / 2) - 1, 0)
        zi = np.maximum(np.searchsorted(Zs, z - Lz / 2) - 1, 0)
        box_offset_yz = np.array([Ys[yi] - y, Zs[:1] - z])
        self.y_slice_lst = [slice(yi_, yi_ + Ny) for yi_, Ny in zip(yi, Nxyz[1])]
        self.y_slice_lst = [self.get_slice(Ys, start, N) for start, N in zip(y - Ly / 2, Nxyz[1])]
        self.z_slice_lst = [slice(None)] * self.N

        self.h2.init_windfield(Nxyz=Nxyz.T.tolist(), dxyz=dxyz[:, 0],
                               box_offset_yz=box_offset_yz.T.tolist(), transport_speed=site.ws)

        for i, (grid, box_offset_x) in enumerate(self.get_grid(site)):
            uvw = site.get_windspeed_grid(grid)
            assert uvw.shape == (3,) + tuple(self.Nxyz[:, i]), (uvw.shape, (3,) + tuple(self.Nxyz[:, i]))
            self.h2[i].set_windfield(uvw, box_offset_x=box_offset_x)
        self.last_windfield_update = - update_interval

    def get_grid(self, site):
        grid_offset_lst = []
        for i, (x, x_offset, Nx, y_slice, z_slice) in enumerate(zip(self.position[0], self.x_offset, self.Nxyz[0],
                                                                    self.y_slice_lst, self.z_slice_lst)):
            axes = site.turbulenceField.get_axes(self.h2.get_time()[i])

            x_ax = axes[0]
            x0, dx = x_ax[0], x_ax[1] - x_ax[0]
            xi = int(np.floor((x - x_offset - x0) / dx))
            N = len(x_ax)
            if xi < 0 or xi + Nx > N:
                # repeat box
                x_slice = np.arange(xi, xi + Nx)
            else:
                x_slice = slice(xi, xi + Nx)
            x_slice = self.get_slice(axes[0], x - x_offset, Nx)
            grid = Grid3D(x_slice, y_slice, z_slice, axes)
            box_offset_x = xi * dx + x0 - x
            grid_offset_lst.append((grid, box_offset_x))
        return grid_offset_lst

    def step(self, flowSimulation):
        time = flowSimulation.time
        if time >= self.last_windfield_update + self.update_interval:
            site = flowSimulation.site
            print('set new wind field')
            for i, (grid, box_offset_x) in enumerate(self.get_grid(site)):
                uvw = flowSimulation.get_windspeed_grid(grid, include_wakes=True, exclude_wake_from=[i])
                # da = xr.DataArray(uvw,dims=['uvw', 'x','y','z'], coords={'uvw':['u','v','w'], 'x':grid.x, 'y':grid.y,'z':grid.z})
                self.h2[i].set_windfield(uvw, box_offset_x=box_offset_x)
            self.last_windfield_update = time
        self.h2.run(time)

    def get_windspeed(self, x, y, z):
        wt_x, wt_y, wt_z = self.position
        return np.array(self.h2.get_uvw(uvw_to_hawc2_gl([x - wt_x, y - wt_y, z - wt_z]).T.tolist())).T


class MultiH2LibDummy():
    def __init__(self, N, D, xyz, suppress_output=True):
        self.N = N
        self.suppress_output = suppress_output
        self.D = D
        self.xyz = xyz

    def __getattr__(self, name):
        if name in {'read_input', 'init', 'init_windfield', 'set_windfield', 'get_time', 'get_sensor_values', 'run'}:
            return lambda *args, self=self, **kwargs: np.zeros((self.N, 1))
        else:
            object.__getattribute__(self, name)

    def __getitem__(self, slice):
        N = len(np.atleast_1d(np.arange(self.N)[slice]))
        return MultiH2LibDummy(N, self.D, self.xyz[:, slice])

    def get_diameter(self):
        return [self.D] * self.N

    def get_rotor_position(self):
        p = np.zeros((self.N, 3))
        p[:, 2] = self.xyz[2]
        return p


class HAWC2FreeWindWindTurbinesDummy(HAWC2FreeWindWindTurbines):
    """Dummy wind turbine with same Dynamiks inteface and behaviour as HAWC2FreeWindWindTurbines,
    but without HAWC2. Usefull to profiling the Dynamiks side of the HAWC2FreeWindWindTurbines inteface"""

    def __init__(self, x, y, htc_filename_lst, types, site,
                 case_name='', windfield_update_interval=5, suppress_output=True):
        assert len(x) == len(y)
        WindTurbines.__init__(self, [os.path.basename(f) for f in htc_filename_lst], N=len(x))
        self.step_handlers.append(self.step)
        self.types = types = np.zeros(len(x), dtype=int) + types
        self.N = N = len(x)
        D = 178
        zH = 119
        x, y = np.asarray(x), np.asarray(y)
        self.h2 = MultiH2LibDummy(N, D=D, xyz=np.array([x, y, x * 0 + zH]), suppress_output=suppress_output)
        z = np.zeros_like(x)
        self.position = np.array([x, y, z], dtype=float)
        self.init_windfield(site, update_interval=windfield_update_interval)

    def ct(self, idx=slice(None)):
        return np.full(self.N, 8 / 9)
