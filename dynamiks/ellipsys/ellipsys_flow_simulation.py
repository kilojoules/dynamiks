import copy
import time as ctime
from dynamiks.flow_simulation import FlowSimulation
from dynamiks.wind_turbines._windTurbines import AeroSectionWindturbine
from dynamiks.views import View, Points
import xarray as xr
import matplotlib.pyplot as plt
from tqdm import tqdm
from numpy import newaxis as na
import numpy as np
import sys
import os


from multiclass_interface import mpi_interface
from dynamiks.utils.timing import time_as, Categories
mpi_interface.activate_mpi(collective_mpi=False)

"""
TODO/Questions:
- pass hawc2 time in get_bladevelocities instead of fspes during initialization
- implement get_windspeed(xyz)->uvw
- input_file: copy grid files from os.path.dirname(input_file) to cwd?
- wt_origo_offset: if None (default), rotor center of first wt will be located in ellipsys center
- determine split between ellipsys and site

"""


class Ellipsys3D_MPI_FlowSimulation(FlowSimulation):
    def __init__(self, windTurbines, input_file=None, wt_origo_offset=[0, 0, 0],
                 sectorangle=240.0, ntheta=128, epsAR=5.6, wind_direction=270,
                 step_handlers=[], binary_path="",
                 MGMAX=6, MBS=2, SHMMAX=1, MGlight=False, SHMComm=4):
        """
        Parameters
        ----------
        windTurbines : WindTurbines
            windTurbines object e.g. dynamiks.wind_turbines.PyWakeWindTurbines, dynamiks.wind_turbines.HAWC2WindTurbines
            see https://dynamiks.pages.windenergy.dtu.dk/dynamiks/notebooks/WindTurbines.html
        input_file : str
            Path to Ellipsys input files (input.dat, grid.T3D and grid.X3D). Current working directory will change to this folder
        wt_origo_offset : array_like, optional
            Origio of windturbine positions in ellipsys domain

        sectorangle : int
            if 0: Actuator line
            if >0: Actuator disk with blade forces smeared over <sectorangle> deg
        wind_direction : int or float, optional
            Wind direction used internally to rotate the wind farm (x is always the turbulence box advection direction).
            Use the EastNorthView to see the wind from the right direction.
        step_handlers : list
            List of step handlers that is called in every time step.
            Step handlers can be:
            - step_handler, i.e. a function, f(flowSimulation)->None
            - (<time_start>, <time_step>, step_handler)
            - (<time_start>, <time_step>, [step_handler1, step_handler2, ...])
        binary_path : str or None
            path to EllipSys3DMPI.so file. Default is None which means in the same folder as this file
            def set_cmdline_arg(self, ):
        MGMAX: int
            Maximum Number of Multi-Grid Levels [-m]
        MBS: int
            Minimum Size of Coarse Blocks [-b]
        SHMMAX: int
            Max number of shared memory cores [-s]
        MGlight: bool
            MG solver full (when False) or light (when True) [-c]
        SHMComm: int
            Shared mem collectives 1=non;2=gather/scatter;3=+allgather [-k]

        """
        from pyellipsys.pyellipsys3d import PyEllipSys3D
        from dynamiks.sites._site import UniformSite

        if input_file and os.path.dirname(input_file) != os.getcwd():
            input_file = os.path.abspath(input_file)
            os.chdir(os.path.dirname(input_file))
        self.el = el = PyEllipSys3D(solver='MPI', path=binary_path, input_file=input_file)
        self.el.params.set_cmdline_arg(MGMAX, MBS, SHMMAX, MGlight, SHMComm)
        el.readin()
        el.initialize()
        grlev = el.ns_contr.grlev
        dt = el.ns_contr.timestep0[grlev]
        self.time_stop = el.ns_contr.mstep[grlev] * dt
        site = UniformSite(ws=1, ti=.1)
        self.wt_origo_offset = np.array(wt_origo_offset, dtype=float)
        assert isinstance(windTurbines, AeroSectionWindturbine)
        self.rank = mpi_interface.rank
        FlowSimulation.__init__(self, site, windTurbines, dt, wind_direction=wind_direction,
                                step_handlers=step_handlers)

        if mpi_interface.main:
            dims = windTurbines.h2.get_rotor_dims()
            assert np.all([dims[0] == d for d in dims])
            _, nrot, nblades = np.shape(dims)
            nsecs = dims[0][0][0]
        else:
            nwt, nrot, nblades, nsecs = 0, 0, 0, 0
        self.nsecs = mpi_interface.comm.bcast(nsecs, root=0)
        self.nblades = mpi_interface.comm.bcast(nblades, root=0)

        self.el.actuatorrotor.initialize(self.n_wt, self.nblades, self.nsecs, ntheta, sectorangle, epsAR)
        self.tuvw = self.tuvw_last = None

    def update_wind_turbine_sensors(self, flowSimulation):
        ""

    def set_aerosection_forces(self, rotor_pos_xi, sec_rel_pos_xibs, f_xibs):
        rotor_pos_e = rotor_pos_xi[:, 0] + self.wt_origo_offset
        sec_rel_pos_xsb = np.moveaxis(sec_rel_pos_xibs[:, 0], 1, 2)
        f_xsb = np.moveaxis(f_xibs[:, 0], 1, 2)
        self.el.actuatorrotor.set_forces_on_blades(
            self.rank + 1,
            self.nblades,
            self.nsecs,
            np.asfortranarray(rotor_pos_e),
            np.asfortranarray(sec_rel_pos_xsb),
            np.asfortranarray(f_xsb))

    @time_as('Ellipsys.extract_flow')
    def _get_windspeed(self, view, include_wakes=True, exclude_wake_from=[], time=None):
        assert include_wakes, f"{self.__class__.__name__} cannot extract wind speed without wakes"

        uvw = self.el.output.extract_flow(view.XYZ.reshape(
            (3, -1)) + self.wt_origo_offset[:, na], time=time).reshape((view.XYZ.shape))
        return uvw

    @property
    def ellipsys_time(self):
        self.el.ns_contr.get_transient_parameters()
        return np.round(self.el.ns_contr.time, 6)

    @time_as('Ellipsys.step')
    def step_ellipsys(self):
        self.el.step()

    @time_as('FlowSimulation.step')
    def step(self):
        self.time = np.round(self.time + self.dt, 6)

        if self.ellipsys_time >= self.time_stop:
            raise ValueError("Ellipsys time_stop reached. Increase msteps to run longer simulations")
        try:
            if self.tuvw is not None:
                self.tuvw_last = self.tuvw

            rotor_pos_xi, sec_rel_pos_xibs = self.windTurbines.get_aerosection_positions()
            sec_pos_xibs = sec_rel_pos_xibs + rotor_pos_xi[:, :, na, na]
            f_xibs = self.windTurbines.get_aerosection_forces()
            self.set_aerosection_forces(rotor_pos_xi, sec_rel_pos_xibs, f_xibs)
        except ChildProcessError:
            rotor_pos_xi = sec_pos_xibs = np.asfortranarray(np.zeros((3, 0)))

        while self.time > self.ellipsys_time:
            self.step_ellipsys()

        try:
            self.tuvw = (self.ellipsys_time, self.get_windspeed(rotor_pos_xi, time=None),
                         self.get_windspeed(sec_pos_xibs.reshape((3, -1)), time=None).reshape(sec_pos_xibs.shape))
        except ChildProcessError:
            pass

        self.step_stephandlers()
