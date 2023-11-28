import numpy as np


def get_xyz(east_north_height, wind_direction):
    if wind_direction == 270:
        return np.asarray(east_north_height)
    theta = np.deg2rad(wind_direction - 270)
    c, s = np.cos(theta), np.sin(theta)
    e, n, h = east_north_height
    return np.array([c * e - s * n, c * n + s * e, h])


def get_east_north_height(xyz, wind_direction):
    if wind_direction == 270:
        return np.asarray(xyz)
    theta = np.deg2rad(270 - wind_direction)
    c, s = np.cos(theta), np.sin(theta)
    x, y, z = xyz
    return np.array([c * x - s * y, c * y + s * x, z])
