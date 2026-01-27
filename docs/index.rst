.. Dynamiks documentation master file, created by
   sphinx-quickstart on Wed Feb 14 09:58:17 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Welcome to Dynamiks's documentation!
====================================


Dynamic wind system simulator


Source code repository and issue tracker:
    https://gitlab.windenergy.dtu.dk/DYNAMIKS/dynamiks


How to Cite
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Version 0.0.4

`Mads M. Pedersen, Julia Steiner, Marcus Binder Nilsen, Jonas Lohmann, Emily Louise Hodgson, Riccardo Riva, Niels Troldborg, S{\o}ren Juhl Andersen, Gunner Larsen, David Robert Verelst and Pierre-Elouan Réthoré. (2026, January).
Dynamiks 0.0.4: An open-source Dynamic Wind System Simulator. DTU Wind, Technical University of Denmark.`

.. code-block:: python

        @article{
                dynamiks,
                title={Dynamiks 0.0.4: An open-source Dynamic Wind System Simulator},
                author={Mads M. Pedersen and Julia Steiner and Marcus Binder Nilsen and Jonas Lohmann and Emily Louise Hodgson and Riccardo Riva and Niels Troldborg and S{\o}ren Juhl Andersen and Gunner Larsen and David Robert Verelst and Pierre-Elouan R\'{e}thor\'{e}},
                url="https://gitlab.windenergy.dtu.dk/DYNAMIKS/dynamiks",
                publisher={DTU Wind, Technical University of Denmark},
                year={2026},
                month={1}
        }
..


Contents
========



.. toctree::
    :maxdepth: 2

    notebooks/Overview
    installation   
    notebooks/Publications
    notebooks/QuickStart

.. toctree::
    :maxdepth: 2
    :caption: Main components

    notebooks/WindTurbines
    notebooks/Site
    notebooks/WindFarmFlowModel

.. toctree::
    :maxdepth: 2
    :caption: Wind farm flow models

    notebooks/DWMFlowSimulation

.. toctree::
    :maxdepth: 2
    :caption: Common

    notebooks/Visualization
    notebooks/Views
    notebooks/StepHandlers
    notebooks/MeanFlowVariations
    notebooks/WindFarmControlSimple
    notebooks/ImplementationDetails
    notebooks/Precursor

