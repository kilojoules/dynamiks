import numpy as np
from multiclass_interface import mpi_interface
from numpy import newaxis as na
from dynamiks.wind_turbines.hawc2_windturbine import AeroSectionCoupling


class ADCoupling(AeroSectionCoupling):
    """While HAWC2 moves forward (ahead of flow model), the wind speed is requested at position of HAWC2 blades.
    I.e. ahead of the positions where the forces were applied"""

    def step(self, flowSimulation):
        while self.h2_time < flowSimulation.time:
            # Get wind speed from flowSimulation and pass to HAWC2.
            # Note, the distributed behaviuor:
            # Each mpi worker (rank<=n_wt) request only the wind speed at the aerosection positions of their own turbine.
            # I.e. there is no collective gathering of positions or wind speeds by rank 0.
            rotor_pos_xi, sec_pos_xibs = self.get_positions()

            uvw_un = flowSimulation.get_windspeed(sec_pos_xibs.reshape((3, -1)), time=self.h2_time)
            uvw_hub_ui = flowSimulation.get_windspeed(rotor_pos_xi, time=self.h2_time)

            self.set_velocities(sec_pos_xibs, uvw_hub_ui, uvw_un)
            self.step_hawc2()


class ADCouplingNoTimeInterp(AeroSectionCoupling):
    """While HAWC2 moves forward (ahead of flow model), the wind speed is requested at position of HAWC2 blades.
    I.e. ahead of the positions where the forces were applied"""

    def step(self, flowSimulation):
        while self.h2_time < flowSimulation.time:
            # Get wind speed from flowSimulation and pass to HAWC2.
            # Note, the distributed behaviuor:
            # Each mpi worker (rank<=n_wt) request only the wind speed at the aerosection positions of their own turbine.
            # I.e. there is no collective gathering of positions or wind speeds by rank 0.
            rotor_pos_xi, sec_pos_xibs = self.get_positions()

            uvw_un = flowSimulation.get_windspeed(sec_pos_xibs.reshape((3, -1)), time=None)
            uvw_hub_ui = flowSimulation.get_windspeed(rotor_pos_xi, time=None)

            self.set_velocities(sec_pos_xibs, uvw_hub_ui, uvw_un)
            self.step_hawc2()


class ALCoupling(AeroSectionCoupling):
    """The wind speed is requested at current blade positions (i.e. where the forces are applied) and then
    HAWC2 is run until its time matches the flow simulation without updating the velocities.
    I.e. the velocities are kept constant during the flow simulation step, even if the time step of HAWC2 is smaller"""

    def step(self, flowSimulation):
        # Get wind speed from flowSimulation and pass to HAWC2.
        # Note, the distributed behaviuor:
        # Each mpi worker (rank<=n_wt) request only the wind speed at the aerosection positions of their own turbine.
        # I.e. there is no collective gathering of positions or wind speeds by rank 0.
        rotor_pos_xi, sec_pos_xibs = self.get_positions()

        uvw_un = flowSimulation.get_windspeed(sec_pos_xibs.reshape((3, -1)), time=None)
        uvw_hub_ui = flowSimulation.get_windspeed(rotor_pos_xi, time=None)
        self.set_velocities(sec_pos_xibs, uvw_hub_ui, uvw_un)
        self.step_hawc2(flowSimulation.time)


class ALExtrapolateCoupling(ALCoupling):
    """The wind speed is extrapolated from the wind speeds at the blade positions in the current and last flow
    simulation step (i.e. where the foreces are/were applied).
    The argument, f, controls the amount of extrapolation:
    1=full extrapolation
    0=No extrapolation (the wind speeds at the positions where the forces were applied in the current time step is used,
    i.e. the velocities are kept constant during the flow simulation step, even if the time step of HAWC2 is smaller"""

    def __init__(self, general_variable_uvw=[1, 2, 3], f=1):
        ALCoupling.__init__(self, general_variable_uvw=general_variable_uvw)
        self.f = f

    def step(self, flowSimulation):
        # Get wind speed from flowSimulation and pass to HAWC2.
        # Note, the distributed behaviuor:
        # Each mpi worker (rank<=n_wt) request only the wind speed at the aerosection positions of their own turbine.
        # I.e. there is no collective gathering of positions or wind speeds by rank 0.

        if not hasattr(self, 'uvw_un_last'):
            rotor_pos_xi, sec_pos_xibs = self.get_positions()
            self.uvw_un_last = flowSimulation.get_windspeed(sec_pos_xibs.reshape((3, -1)), time=None)
            self.uvw_hub_ui_last = flowSimulation.get_windspeed(rotor_pos_xi, time=None)

        uvw_un_last_last, uvw_hub_ui_last_last = self.uvw_un_last, self.uvw_hub_ui_last
        rotor_pos_xi, sec_pos_xibs = self.get_positions()
        self.uvw_un_last = flowSimulation.get_windspeed(sec_pos_xibs.reshape((3, -1)), time=None)
        self.uvw_hub_ui_last = flowSimulation.get_windspeed(rotor_pos_xi, time=None)

        while self.h2_time < flowSimulation.time:
            f = (self.h2_time - (flowSimulation.time - flowSimulation.dt)) / flowSimulation.dt * self.f
            uvw_un = self.uvw_un_last + (self.uvw_un_last - uvw_un_last_last) * f
            uvw_hub_ui = self.uvw_hub_ui_last + (self.uvw_hub_ui_last - uvw_hub_ui_last_last) * f
            self.set_velocities(sec_pos_xibs, uvw_hub_ui, uvw_un)
            self.step_hawc2()
