from dy_wake.dwm.step_handlers.data_dumper import DataDumper
import matplotlib.pyplot as plt
from py_wake.utils.plotting import setup_plot
from dy_wake.utils.test_utils import npt, DefaultDWMFlowSimulation


def test_windspeed_and_production():
    ws_dumper = DataDumper(data_dumper_function=lambda fs:
                           [[fs.windTurbines.rotor_avg_windspeed(idx=wt, include_wakes=wakes)[0]
                             for wakes in [False, True]] for wt in [0, 1, 2]],
                           coords={'wt': [0, 1, 2], 'wakes': [False, True]})

    power_dumper = DataDumper(data_dumper_function=lambda fs: [[fs.windTurbines.power(wt, wakes)
                                                                for wakes in [False, True]] for wt in [0, 1, 2]],
                              coords={'wt': [0, 1, 2], 'wakes': [False, True]})
    step_handlers = [ws_dumper, power_dumper]

    fs = DefaultDWMFlowSimulation(x=[-5 * 80, 0, 80 * 5], y=[0, 0, 0], site='mann', step_handlers=step_handlers)

    fs.step()
    da = power_dumper.to_xarray()  # test to_xarray with only one time stamp
    assert da.shape == (1, 3, 2)
    # fs.visualize(100)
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

    npt.assert_allclose((ws.sel(wakes=True) / ws.sel(wakes=False)).min('time'), [1., 0.678535, 0.676728], atol=0.001)
    npt.assert_allclose((ws.sel(wakes=True) / ws.sel(wakes=False))
                        [60:].max('time'), [1., 0.895248, 0.794417], atol=0.001)

    # wake_loss (max, min and mean)
    eff = power.sel(wakes=True) / power.sel(wakes=False)
    npt.assert_allclose(1 - eff.min('time'), [0., 0.701778, 0.688708], atol=0.001)
    npt.assert_allclose(1 - eff[60:].max('time'), [0., 0.193824, 0.452643], atol=0.002)
    npt.assert_allclose(1 - eff[60:].mean('time'), [0., 0.449697, 0.608407], atol=0.001)
