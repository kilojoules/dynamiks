from dynamiks.utils.test_utils import DefaultDWMFlowSimulation
from dynamiks.views import XYView, XZView, YZView, EastNorthView
import matplotlib.pyplot as plt
import numpy as np


def test_views():

    for wd in [270, 300, 0]:
        x_lst = np.linspace(-200, 500, 20)
        y_lst = np.linspace(-200, 500, 20)
        z_lst = np.linspace(0, 200, 20)
        view_lst = [XYView(z=70, x=x_lst, y=y_lst),
                    XZView(y=0, x=x_lst, z=z_lst),
                    YZView(x=100, y=y_lst, z=z_lst),
                    EastNorthView(h=70, east=x_lst, north=y_lst)]
        fs = DefaultDWMFlowSimulation(x=[200, 0], y=[0, 100], wd=wd, site='uniform')
        fs.run(10)

        axes = plt.subplots(2, 2)[1].flatten()
        for view, ax in zip(view_lst, axes):
            view.ax = ax
            fs.visualize(fs.time + 1, dt=1, view=view)
            ax.set_title(view.__class__.__name__)
        plt.suptitle(f'{wd}deg')
    if 0:
        plt.show()
    plt.close('all')
