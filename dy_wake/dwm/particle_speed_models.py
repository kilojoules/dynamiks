import numpy as np


class ParticleSpeedModel():
    def __init__(self, update_initial_speed=True):
        self.update_initial_speed = update_initial_speed
        self._alpha = None

    @property
    def alpha(self):
        if self._alpha is None:
            fs = self.flowSimulation
            wc = fs.fc * fs.dt * 2 * np.pi
            # alpha for low pass filter with <wc> cut-off frequency, see https://dsp.stackexchange.com/a/40465
            self._alpha = np.cos(wc) - 1 + np.sqrt(np.cos(wc) ** 2 - 4 * np.cos(wc) + 3)
        return self._alpha

    def initial_speed(self, windTurbine=None):
        if windTurbine is None:
            return np.array([self.flowSimulation.site.ws, 0, 0], dtype=float)
        return windTurbine.rotor_avg_windspeed(include_wakes=True)[:, 0]

    def __call__(self, position, velocity):
        uvw = self.flowSimulation.site.get_windspeed(*position)
        return velocity + self.alpha * (uvw - velocity)  # low pass filter particle velocity
