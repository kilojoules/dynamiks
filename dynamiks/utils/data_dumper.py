import numpy as np
import xarray as xr
from numpy import newaxis as na
from dynamiks.visualizers._visualizers import DataDumperVisualizer
from dynamiks.views import View
import os
import shutil
import math
import zarr


class DataDumper:

    def __init__(self, data_dumper_function, coords={}, time_step_interval=None):
        self.data_dumper_function = data_dumper_function
        self.time_step_interval = time_step_interval
        self.coords = coords
        self.data = []
        self.time = []
        self.time_step = 0

    def __call__(self, flowSimulation):
        if (self.time_step_interval is None or self.time_step % self.time_step_interval == 0):
            self.data.append(self.data_dumper_function(flowSimulation))
            self.time.append(flowSimulation.time)
        self.time_step += 1

    def to_xarray(self):
        data = np.array(self.data)

        dims = ['time'] + [k for k, v in self.coords.items() if not isinstance(v, tuple)]
        dims.extend([f'dim_{i}' for i in range(len(dims), len(data.shape))])
        if len(data) == 0:
            data = None
        return xr.DataArray(data, dims=dims, coords={'time': self.time, **self.coords})

    def get_visualizer(self):
        return DataDumperVisualizer(self)

    def get_view(self, ax=None, **ax_init_kwargs):
        return View(visualizers=[self.get_visualizer()], ax=ax, **ax_init_kwargs)


class ZarrDataDumper(DataDumper):
    """Memory limited DataDumper that dumps data to zarr files whenever the buffer is full.
    The buffer size is controlled via the memory_limit_MB argument
    """

    def __init__(self, data_dumper_function, coords={}, time_step_interval=None, memory_limit_MB=256, path=None):
        DataDumper.__init__(self, data_dumper_function, coords, time_step_interval)
        self.path = path if path else f'tmp/{os.getpid()}/{self.data_dumper_function.__hash__()}.zarr'
        self.cleanup()
        entry_size_MB = (np.prod([max(len(coords[i]), 1) for i in coords]) * 8 / 1024**2)
        self.n_buffer = max(int(memory_limit_MB / entry_size_MB), 1)

    def __call__(self, flowSimulation):
        DataDumper.__call__(self, flowSimulation)
        if len(self.data) > self.n_buffer:
            self.save_to_disk()

    def to_xarray(self):
        if self.data:
            self.save_to_disk()
            da = xr.open_zarr(self.path).__xarray_dataarray_variable__
            return da
        else:
            return DataDumper.to_xarray(self)

    def cleanup(self):
        if os.path.exists(self.path):
            shutil.rmtree(self.path)

    def save_to_disk(self):
        if self.data:
            da = DataDumper.to_xarray(self)
            if os.path.exists(self.path):
                da.chunk(-1).to_zarr(self.path, mode="a", append_dim='time')
            else:
                da.chunk(-1).to_zarr(self.path, mode="w")
            self.data = []
            self.time = []
