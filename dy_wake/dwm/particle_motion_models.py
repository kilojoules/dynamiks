import numpy as np


class ParticleMotionModel():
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

    def __call__(self, position_xip, velocity_uip):
        fs = self.flowSimulation
        assert position_xip.shape == velocity_uip.shape == (3, fs.n_wt, fs.n_particles)
        uvw = self.flowSimulation.site.get_windspeed(*position_xip)
        velocity = velocity_uip + self.alpha * (uvw - velocity_uip)  # low pass filter particle velocity
        position = position_xip + velocity * self.flowSimulation.dt
        return position, velocity


class HillVortexParticleMotion(ParticleMotionModel):
    def __call__(self, position_xip, velocity_uip):
        position_xip, velocity_uip = ParticleMotionModel.__call__(self, position_xip, velocity_uip)
        fs = self.flowSimulation
        dt = fs.dt
        for i in range(fs.n_wt):
            yaw, tilt = fs.windTurbines[i].yaw_tilt()
            x_p = position_xip[0, i]
            delta_U_w = np.array([p.deficit_norm_magnitude([x - p.initial_position[0]])[0]
                                 for p, x in zip(fs.particle_profiles[i], x_p)])
            y, t = np.deg2rad(yaw), np.deg2rad(tilt)
            # total angle
            total = np.arctan(np.hypot(np.tan(y), np.tan(t)))
            u_def = -0.4 * delta_U_w * np.cos(total)
            v_def = -0.4 * delta_U_w * np.sin(y)
            w_def = 0.4 * delta_U_w * np.sin(t)

            position_xip[:, i] += np.array([u_def, v_def, w_def]) * dt
        return position_xip, velocity_uip
