from dynamiks.utils.data_dumper import DataDumper
from dynamiks.visualizers.visualizer_utils import AxesInitializer, InteractiveFigure, ParticleVisualizer
from dynamiks.dwm.flow_simulation import DWMFlowSimulation
from dynamiks.dwm.particle_deficit_profiles.pywake_deficit_wrapper import PyWakeDeficitGenerator
from dynamiks.sites._site import TurbulenceFieldSite
from dynamiks.sites.turbulence_fields import RandomTurbulence
from dynamiks.wind_turbines.pywake_windturbines import PyWakeWindTurbines
import matplotlib.pyplot as plt
import numpy as np
from py_wake.deficit_models.fuga import FugaDeficit
from py_wake.deficit_models.gaussian import BastankhahGaussianDeficit, NiayifarGaussianDeficit
from py_wake.examples.data.hornsrev1 import V80
from dynamiks.views import XYView, YView, Points
from dynamiks.utils.test_utils import npt, DefaultDWMFlowSimulation
from dynamiks.visualizers.flow_visualizers import Flow1DVisualizer
from dynamiks.dwm.added_turbulence_models import AutoScalingIsotropicMannTurbulence
import pytest
from dynamiks.dwm.particle_motion_models import ParticleMotionModel
from dynamiks.dwm.particle_deficit_profiles.ainslie import jDWMAinslieGenerator


def test_pywake_wrapper():
    plot = 0
    ws = 10
    x, y = [0, 0, 0, 100], [0, 300, 200, 50]
    turbfield = RandomTurbulence(ti=0, ws=10)
    site = TurbulenceFieldSite(ws=ws, turbulenceField=turbfield)

    wt = PyWakeWindTurbines(x, y, V80())
    deficit_model = FugaDeficit()

    step_handlers = []
    ref = [0., 0., 0., 0., 0., 0.122, 0.415, 0.925, 1.656,
           2.105, 2.427, 2.439, 2.401, 2.354, 2.341, 2.334, 2.323, 2.334, 2.336, 2.325]
    if plot:
        px = 500
        py = np.linspace(-200, 400, 1000)
        pz = py * 0 + 70

        ifig = InteractiveFigure(figsize=(10, 8))

        ax1, ax2, ax3 = ifig.subplots(1, 3)

        y_lst = np.arange(-200, 400, 10)

        def draw(fs):
            ax3.plot(tsd.time, tsd.data)
            ax1.plot(y_lst * 0 + 500, y_lst, '--k')
            ax1.plot(500, 0, '.k')
            ax3.plot(np.arange(1, 97, 5), ref, 'xk')

        view1 = XYView(y=None, z=None, ax=ax1, xlim=[-100, 800])
        step_handlers = [
            AxesInitializer(ax=ax1, xlim=[-100, 800], ylim=None),
            AxesInitializer(ax=ax2, ylim=[5, 11]),
            AxesInitializer(ax=ax3, ylim=[-.1, 3]),
            Flow1DVisualizer(view=YView(x=500, z=70, y=y_lst, ax=ax2)),
            ParticleVisualizer(True, view1),
            draw,
            ifig,
        ]

    tsd = DataDumper(data_dumper_function=lambda fs: fs.get_deficit(Points(500, 0, 70))[0], coords={})
    step_handlers.append(tsd)

    fs = DWMFlowSimulation(site, windTurbines=wt, dt=1,
                           particleDeficitGenerator=PyWakeDeficitGenerator(deficitModel=deficit_model),
                           d_particle=2,
                           n_particles=10,
                           addedTurbulenceModel=None,
                           particleMotionModel=ParticleMotionModel(temporal_filter=0.1),
                           step_handlers=step_handlers
                           )

    fs.run(100, verbose=False)

    # print(list(np.round(np.squeeze(tsd.data[::5]), 3)))
    npt.assert_array_almost_equal(np.squeeze(tsd.data[::5]),
                                  ref, 3)


@pytest.mark.parametrize("l,deficit_generator,wake_width_ref,ref", [
    ('Fuga', PyWakeDeficitGenerator(deficitModel=FugaDeficit()), 200,
     [-0.05, -0.04, -0.02, 0.06, 0.35, 0.96, 1.82, 2.51, 2.55, 1.9, 1.1, 0.81, 1.15, 1.6, 1.75, 1.73, 1.75, 1.58, 1.05, 0.46]),
    ('Bastankhah', PyWakeDeficitGenerator(deficitModel=BastankhahGaussianDeficit()), 148,
     [0.0, 0.0, 0.0, 0.03, 0.26, 1.14, 2.84, 4.49, 5.01, 3.45, 1.28, 0.65, 1.58, 2.78, 2.68, 2.19, 2.7, 2.76, 1.52, 0.43]),
    ('Niayifar', PyWakeDeficitGenerator(deficitModel=NiayifarGaussianDeficit()), 184,
     [0.0, 0.0, 0.01, 0.09, 0.36, 1.03, 2.06, 3.08, 3.4, 2.55, 1.32, 0.84, 1.24, 1.79, 1.92, 1.84, 1.92, 1.77, 1.16, 0.5]),
    ('ainslie', jDWMAinslieGenerator(), 120,
     [0.0, 0.0, 0.0, 0.0, 0.06, 1.19, 3.89, 6.24, 6.23, 3.91, 1.03, 0.24, 2.07, 4.28, 3.79, 2.35, 3.84, 4.25, 1.98, 0.2])])
def test_profiles(l, deficit_generator, wake_width_ref, ref):
    ws = 10
    ti = .12
    x, y = [0, 0, 0, 100], [0, 300, 200, 50]

    step_handlers = []
    py = np.linspace(-200, 400, 1000)
    px = py * 0 + 500
    pz = py * 0 + 70

    fs = DefaultDWMFlowSimulation(x, y, ws=ws, ti=ti, site='uniform', wakeDeficitModel=deficit_generator,
                                  step_handlers=step_handlers)
    fs.run(100)

    deficit = fs.get_deficit(Points(px, py, pz))[0]
    wake_width = np.array([fs.windTurbinesParticles[i].get_wake_radius(fs.particle_position_xip[0, i])[0] * 2
                           for i in range(4)])
    if 0:
        fs.show(view=XYView(x=np.linspace(-100, 800), y=np.linspace(-200, 500), z=70), show=False)

        c = plt.plot(deficit * 50 + px, py, label=l)[0].get_color()
        plt.plot(deficit[::50] * 50 + px[0], py[::50], '.', color=c)
        plt.plot(np.array(ref) * 50 + px[0], py[::50], 'x', label='ref')
        plt.axvline(px[0], color='k', ls=':')
        for i, c in enumerate(['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']):
            plt.plot(fs.particle_position_xip[0, i], fs.particle_position_xip[1, i] - wake_width[i] / 2, '_', color=c)
            plt.plot(fs.particle_position_xip[0, i], fs.particle_position_xip[1, i] + wake_width[i] / 2, '_', color=c)

        x, y = fs.particle_position_xip[:2, 1, 7]
        plt.plot(x, y - wake_width[1, 7] / 2, '_k')
        plt.plot(x, y + wake_width[1, 7] / 2, '_k')

        plt.legend()
        plt.show()
        print(list(np.round(deficit[::50], 2)))
        print(wake_width[1, 7])

    npt.assert_array_almost_equal(ref, deficit[::50], 2)
    npt.assert_allclose(wake_width_ref, wake_width[1, 7], atol=0.5)


def test_ainslie():
    try:
        import jDWM
    except ModuleNotFoundError:
        pytest.xfail("jDWM not present")
    from jDWM import EddyViscosityModel
    from dynamiks.dwm.particle_deficit_profiles.ainslie import jDWMAinslieGenerator

    fs = DefaultDWMFlowSimulation(
        x=[0, 400], y=[0, 0],
        dt=0.01,
        wakeDeficitModel=jDWMAinslieGenerator(),
        addedTurbulenceModel=AutoScalingIsotropicMannTurbulence(),

    )
    # new boundary particle 1m downstream of wt1
    fs.windTurbines.rotor_position[0, 1] = 401
    fs.d_particle = 0
    fs.step()
    fs.windTurbines.rotor_position[0, 1] = 400
    fs.d_particle = 160
    # failed previously when trying to calculate deficit profile upstream of boundary particle initial position
    fs.run(20)


if __name__ == '__main__':
    test_profiles()
