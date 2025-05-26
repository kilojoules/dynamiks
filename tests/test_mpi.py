import pytest
from pathlib import Path
import shutil
from dynamiks.wind_turbines.hawc2_windturbine import HAWC2WindTurbines, ADCoupling
from dynamiks.sites.turbulence_fields import MannTurbulenceField
from h2lib_tests.test_files import tfp as h2lib_tfp
from wetb.hawc2.htc_file import HTCFile
from wetb import gtsdf
import os
from dynamiks.utils.test_utils import npt
from contextlib import contextmanager
from dynamiks.utils.timing import time_as, fmt_timings, time_all, time_category
from dynamiks.utils import timing
from dynamiks.utils.test_utils import npt, tfp, DefaultDWMFlowSimulation, EllipsysMockFlowSimulation
from h2lib_tests.test_files import tfp as h2lib_tfp
from dynamiks.sites._site import TurbulenceFieldSite
from multiclass_interface import mpi_interface
from dynamiks.dwm.dwm_flow_simulation import DWMFlowSimulation
from dynamiks.dwm.particle_deficit_profiles.pywake_deficit_wrapper import PyWakeDeficitGenerator
from py_wake.deficit_models.no_wake import NoWakeDeficit
from dynamiks.dwm.particle_motion_models import ParticleMotionModel
import traceback
from pathlib import Path
import dynamiks
import time
import sys

import numpy as np


def mpirun(f):
    try:
        import mpi4py
        assert shutil.which('mpirun') is not None
    except Exception:
        return lambda: pytest.xfail('mpirun or mpi4py missing')

    if 'File "<string>", line 1, in <module>' in traceback.format_stack()[0]:
        return f
    else:
        n = f.__name__

        def wrap():
            exe = sys.executable.replace("\\", "/")
            cmd = f'''mpirun -n 4 {exe} -c "from tests.test_mpi import {n}; {n}()"'''
            # print(cmd)
            cwd = os.getcwd()
            try:
                os.chdir(os.path.dirname(dynamiks.__file__) + '/../')
                with tmp_dtu10mw() as p:
                    assert os.system(cmd) == 0, n
            finally:
                os.chdir(cwd)
        wrap.__name__ = n
        return wrap


def run_mpi_sensor_test(collective_mpi):
    from multiclass_interface import mpi_interface
    mpi_interface.activate_mpi(collective_mpi=collective_mpi)
    wts = HAWC2WindTurbines(x=[0, 500], y=[0, 0], htc_lst=["tmp_dtu10mw/htc/tmp.htc"], suppress_output=1)
    try:
        wts.add_sensor('sensor1', 'general variable 1 0',
                       setter=lambda wt, value: wt.h2.set_variable_sensor_value(1, value), expose=1)
        wts.h2.run(1)
        wts.sensor1 = [10, 0]
        wts.h2.run(2)
        wts.sensor1 = [0, 10]
        wts.h2.run(3)
        wts.sensor1 = 10
        wts.h2.run(4)
    except ChildProcessError:
        pass


@contextmanager
def tmp_dtu10mw():
    p = Path('tmp_dtu10mw')
    if p.exists():
        shutil.rmtree(p)
    shutil.copytree(h2lib_tfp + "DTU_10_MW", p)
    yield p
    shutil.rmtree(p)


@pytest.mark.parametrize('collective_mpi', [False, True])
def test_mpi_sensors(collective_mpi):
    try:
        import mpi4py
        assert shutil.which('mpirun') is not None
    except Exception:
        pytest.xfail('mpirun or mpi4py missing')

    with tmp_dtu10mw() as p:
        htc = HTCFile(p / "htc/DTU_10MW_RWT.htc")
        htc.simulation.newmark.deltat = 1
        htc.output.sensors.clear()
        htc.output.add_sensor('general', 'variable', [1, 0, '$name(sensor1)'])
        htc.set_name('tmp')
        htc.save()
        os.system(
            f'mpirun -n 3 python -c "from tests.test_mpi import run_mpi_sensor_test; run_mpi_sensor_test({collective_mpi})"')
        res0, res1 = [gtsdf.load(os.path.join(htc.modelpath, f'res/tmp_wt{i}.hdf5'))[1] for i in [0, 1]]
        npt.assert_array_equal(res0[:, 0], [0, 10, 0, 10])
        npt.assert_array_equal(res1[:, 0], [0, 0, 10, 10])
        # print ("done", collective_mpi)


@mpirun
def test_mpi_collective_timings():
    mpi_interface.activate_mpi(True)
    timing.time_all()
    turbfield = MannTurbulenceField.from_netcdf(
        tfp + "mann_turb/Hipersim_mann_l29.4_ae1.0000_g3.9_h0_1024x128x32_9.600x9.60x9.60_s0001.nc")
    site = TurbulenceFieldSite(ws=10, turbulenceField=turbfield, turbulence_offset=(-2500, -100, 10))

    htc_lst = ["tmp_dtu10mw/htc/DTU_10MW_RWT.htc"]

    wt = HAWC2WindTurbines(x=[-2500, 500, 7330.4], y=[50, 100, 150], htc_lst=htc_lst,
                           types=[0, 0, 0], suppress_output=1)
    fs = DWMFlowSimulation(site, windTurbines=wt, dt=.2, d_particle=2, n_particles=100,
                           particleDeficitGenerator=PyWakeDeficitGenerator(deficitModel=NoWakeDeficit()),
                           particleMotionModel=ParticleMotionModel(temporal_filter=0.1))

    fs.windTurbines.coupling.windfield_update_interval = 0.4
    fs.run(1)
    #print('done', mpi_interface.rank)
    # print(fmt_timings())
    #print (timing.timings_dict)
    assert len(timing.timings_dict['HAWC2Windturbines.step']) == 5, len(timing.timings_dict['HAWC2.step'])
    assert np.sum(timing.timings_dict['HAWC2Windturbines.step']) > 1


@mpirun
def test_mpi_noncollective_timings():
    mpi_interface.activate_mpi(collective_mpi=False)
    timing.time_all()
    htc = HTCFile("tmp_dtu10mw/htc/DTU_10MW_RWT.htc")
    htc.aerodrag.delete()
    htc.aero.aerosections = 10
    htc.new_htc_structure.main_body__7.nbodies = 1
    htc.simulation.newmark.deltat = 0.05

    wts = HAWC2WindTurbines(x=[0, 0], y=[0, 500], htc_lst=[htc], suppress_output=1, coupling=ADCoupling())
    ws, ti = 10, .1
    turbfield = MannTurbulenceField.from_netcdf(
        tfp + "mann_turb/Hipersim_mann_l29.4_ae1.0000_g3.9_h0_1024x128x32_9.600x9.60x9.60_s0001.nc")
    turbfield.scale_TI(TI=ti, U=ws)
    site = TurbulenceFieldSite(ws=ws, turbulenceField=turbfield, turbulence_offset=(-2500, -100, 20))

    fs = EllipsysMockFlowSimulation(site=site, windTurbines=wts, dt=.1)
    fs.run(0.5)
    # print('done', mpi_interface.rank)

    # print(f"######### {mpi_interface.rank} ####\n {fmt_timings()}\n{timing.timings_dict}!!!!!!!!!\n", flush=True)
    assert len(timing.timings_dict['HAWC2.step']) == 15, len(timing.timings_dict['HAWC2.step'])
    assert np.sum(timing.timings_dict['HAWC2.step']) > [0.1]
