import pytest
from pathlib import Path
import shutil
from dynamiks.wind_turbines.hawc2_windturbine import HAWC2WindTurbines
from h2lib_tests.test_files import tfp as h2lib_tfp
from wetb.hawc2.htc_file import HTCFile
from wetb import gtsdf
import os
from dynamiks.utils.test_utils import npt
from contextlib import contextmanager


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
    
    

@pytest.mark.parametrize('collective_mpi',[False, True])
def test_mpi_sensors(collective_mpi):
    try:
        import mpi4py
        assert shutil.which('mpirun') is not None
    except Exception:
        pytest.xfail('mpirun or mpi4py missing')
        
    with tmp_dtu10mw() as p:
        print (p)
        htc = HTCFile(p/"htc/DTU_10MW_RWT.htc")
        htc.simulation.newmark.deltat = 1
        htc.output.sensors.clear()
        htc.output.add_sensor('general', 'variable', [1, 0, '$name(sensor1)'])
        htc.set_name('tmp')
        htc.save()
        os.system(f'mpirun -n 3 python -c "from tests.test_mpi import run_mpi_sensor_test; run_mpi_sensor_test({collective_mpi})"')
        res0, res1 = [gtsdf.load(os.path.join(htc.modelpath, f'res/tmp_wt{i}.hdf5'))[1] for i in [0, 1]]
        npt.assert_array_equal(res0[:, 0], [0, 10, 0, 10])
        npt.assert_array_equal(res1[:, 0], [0, 0, 10, 10])
        print ("done", collective_mpi)

