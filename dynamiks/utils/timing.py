import time
import functools
from enum import auto, Enum, unique
import numpy as np

Categories = set()

timings_dict = {}


def wrap(f, category):
    Categories.add(category)

    @functools.wraps(f)
    def decor(*args, **kwargs):
        if category in timings_dict:
            t_start = time.time()
            res = f(*args, **kwargs)
            n, t_sum = timings_dict.get(category, (0, 0))
            timings_dict[category] = (n + 1, t_sum + time.time() - t_start)
            return res
        else:
            return f(*args, **kwargs)
    return decor


def time_as(category):
    if callable(category):
        return wrap(category, category.__name__)
    else:
        def wrapf(f):
            return wrap(f, category)
        return wrapf


def time_all():
    for cat in Categories:
        timings_dict[cat] = (0, 0)


def time_category(category_lst):
    for cat in np.atleast_1d(category_lst).tolist():
        timings_dict[cat] = (0, 0)


def reset():
    for cat in timings_dict:
        timings_dict[cat] = (0, 0)


def fmt_timings():
    if timings_dict:
        keys, values = zip(*timings_dict.items())
        n, t = zip(*values)
        return "\n".join([f'{keys[i]}: {n[i]}, {t[i]}' for i in np.argsort(t)])
