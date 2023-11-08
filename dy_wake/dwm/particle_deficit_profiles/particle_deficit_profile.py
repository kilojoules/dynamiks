from abc import ABC, abstractmethod
import numpy as np
from numpy import newaxis as na


class ParticleDeficitGenerator(ABC):
    @abstractmethod
    def new_particle_deficit(self, initial_position, windTurbine, u0, u_eff):
        ""


class ParticleDeficitProfile(ABC):

    def __init__(self, generator, particle_position_function, u_scale):
        self.generator = generator
        self._initial_position = None
        self._u_scale = u_scale
        self.particle_position_function = particle_position_function

    @property
    def x(self):
        return self.particle_position_function()[0]

    @property
    def initial_position(self):
        if self._initial_position is None:
            return self.particle_position_function()
        else:
            return self._initial_position

    def emit(self):
        self._initial_position = self.particle_position_function()

    def u_scale(self, rel_y=0, rel_z=0):
        return np.atleast_1d(self._u_scale)

    def get_rel_xyz(self, rel_y, rel_z):
        rel_x = self.x - self.initial_position[0]
        shape = [np.shape(np.atleast_1d(v)) for v in [rel_y, rel_z]][isinstance(rel_y, (int, float))]
        return [(np.zeros(shape) + xyz) for xyz in [rel_x, rel_y, rel_z]]

    def get_profile_norm(self, rel_y, rel_z):
        xyz = self.get_rel_xyz(rel_y, rel_z)
        return self._get_profile_norm(*xyz)

    def get_profile(self, rel_y, rel_z):
        return self.get_profile_norm(rel_y, rel_z) * self.u_scale(rel_y, rel_z)

    def get_profile_norm_gradient(self, rel_y, rel_z):
        xyz = self.get_rel_xyz(rel_y, rel_z)
        return self._get_profile_norm_gradient(*xyz)

    @abstractmethod
    def _get_profile_norm(self, rel_x, rel_y, rel_z):
        ""

    @abstractmethod
    def deficit_norm_magnitude(self, rel_x):
        ""

    @abstractmethod
    def _get_profile_norm_gradient(self, rel_x, rel_y, rel_z):
        ""


class ParticleNoWakeProfile(ParticleDeficitProfile):
    def __init__(self, generator, particle_position):
        ParticleDeficitProfile.__init__(self, generator, particle_position, u_scale=0)

    def _get_profile_norm(self, rel_x, rel_y, rel_z):
        return np.zeros_like(rel_y)

    def _get_profile_norm_gradient(self, rel_x, rel_y, rel_z):
        return np.zeros_like(rel_y)

    def deficit_norm_magnitude(self, rel_x):
        return np.zeros_like(rel_x)
