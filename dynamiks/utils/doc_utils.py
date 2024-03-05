import os

from dynamiks.dwm.flow_simulation import DWMFlowSimulation
import matplotlib.pyplot as plt

# redo cached animation
# os.environ['SPHINXBUILD']="redo"

# use cached animation
# import os; os.environ['SPHINXBUILD']=""

# from dynamiks.utils import doc_utils # use cached animations in sphinx documentation

if 'SPHINXBUILD' in os.environ:

    def show_cached_animation(fs, *args, id, **kwargs):
        name = f"cached_{id}.gif"
        if not os.path.isfile(name) or os.environ['SPHINXBUILD'] == 'redo':
            fs.animate(*args, **kwargs, filename=name)
        plt.close()
        from IPython.display import HTML
        return HTML(f'<img src="{name}">')

    DWMFlowSimulation.visualize = show_cached_animation
