import numpy as np


class NoProjection():
    def __call__(self, profile, *_, **__):
        return profile


class FullProjection():
    def __call__(self, profile, yaw_dir, wind_direction, tilt_dir):
        """Map defict profiile from rotor to uvw global coordinates.
        rotor coordinates: (normal, horizontal, tilted up)
        """

        if ((yaw_dir is not None and yaw_dir != wind_direction) or
                (tilt_dir is not None and tilt_dir != 0)):
            a, b = np.deg2rad(tilt_dir), -np.deg2rad(yaw_dir - wind_direction)
            ca, cb, sa, sb = np.cos(a), np.cos(b), np.sin(a), np.sin(b)
            My_a = np.array([[ca, 0, sa],
                             [0, 1, 0],
                             [-sa, 0, ca]])
            Mz_b = np.array([[cb, -sb, 0],
                            [sb, ca, 0],
                            [0, 0, 1]])

            return np.einsum('ij,j...->i...', My_a @ Mz_b, profile)
        else:
            return profile
