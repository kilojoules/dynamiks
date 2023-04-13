from abc import ABC, abstractmethod
import numpy as np


class ParticleDeficitGenerator(ABC):
    @abstractmethod
    def new_particle_deficit(self, initial_position, windTurbine, u0, u_eff):
        ""


class ParticleDeficitProfile(ABC):

    def __init__(self, generator, particle_position_function, u_scale, spatial_unit=1):
        self.generator = generator
        self.initial_position = particle_position_function()
        self.u_scale = u_scale
        self.spatial_unit = spatial_unit
        self.particle_position_function = particle_position_function

    @property
    def x(self):
        return self.particle_position_function()[0]

    def get_profile(self, rel_y, rel_z):
        rel_x = self.x - self.initial_position[0]
        shape = [np.shape(np.atleast_1d(v)) for v in [rel_y, rel_z]][isinstance(rel_y, (int, float))]
        return self.u_scale * self._get_profile(*[(np.zeros(shape) + xyz) / self.spatial_unit
                                                  for xyz in [rel_x, rel_y, rel_z]])

    @abstractmethod
    def _get_profile(self, rel_x, rel_y, rel_z):
        ""


class ParticleNoWakeProfile(ParticleDeficitProfile):
    def __init__(self, generator, particle_position):
        ParticleDeficitProfile.__init__(self, generator, particle_position, u_scale=0, spatial_unit=1)

    def _get_profile(self, rel_x, rel_y, rel_z):
        return np.zeros_like(rel_y)
