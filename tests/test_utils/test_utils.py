from dynamiks.utils.data_dumper import DataDumper, ZarrDataDumper
import numpy as np
import shutil
from pathlib import Path
import os
from dynamiks.utils.test_utils import npt
from py_wake.utils.profiling import timeit


def test_data_dumper_concurrent():
    class FunctionWrapper:
        def __init__(self, func, unique_id):
            self.func = func
            self.unique_id = unique_id

        def __call__(self, *args, **kwargs):
            return self.func(*args, **kwargs)

        def __hash__(self):
            return hash(self.unique_id)

    def data_dumper_fct(fs):
        # add random numbers otherwise data is compressed to nothing
        return np.ones(fs.shape) * fs.time + np.random.random(fs.shape)

    class dummyFS:
        def __init__(self, time, shape):
            self.time = time
            self.shape = shape

    def runner(N, id0, memory_limit_MB=None):
        shape = (3, 50, 30, 20)
        coords = {'uvw': [0, 1, 2], 'x': np.linspace(0, 10, shape[1]),
                  'y': np.linspace(0, 20, shape[2]), 'z': np.linspace(0, 5, shape[3])}
        if memory_limit_MB is None:
            dd = [DataDumper(FunctionWrapper(data_dumper_fct, i + id0), coords=coords, time_step_interval=None)
                  for i in range(N)]
        else:
            dd = [ZarrDataDumper(FunctionWrapper(data_dumper_fct, i + id0), coords=coords, time_step_interval=None, memory_limit_MB=memory_limit_MB)
                  for i in range(N)]
        dd[0].to_xarray()
        fs = dummyFS(0, shape)
        for i in range(30):
            for dd_ in dd:
                dd_(fs)
            fs.time += 1
        out = [dd_.to_xarray() for dd_ in dd]
        return out, dd

    if os.path.exists('./tmp'):
        shutil.rmtree('./tmp/')
    np.random.seed(0)
    (out, dd), t = timeit(runner)(4, 0, 8)
    np.random.seed(0)
    (out2, dd2), t2 = timeit(runner)(4, 4)

    # __xarray_dataarray_variable__ contains zarr.json + 3 chunk files
    assert len([f for f in (Path(dd[0].path) / '__xarray_dataarray_variable__').rglob('*') if f.is_file()]) == 4

    print(t, t2)
    for i in range(len(out)):
        npt.assert_array_equal(out[i], out2[i])

    for dd_ in dd:
        dd_.cleanup()
    folder = Path('./tmp')
    files = [f for f in folder.rglob("*") if f.is_file()]
    assert not files, f"Files found in ./tmp: {files}"
    shutil.rmtree('./tmp')
