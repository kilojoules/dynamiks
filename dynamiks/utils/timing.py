import time
import functools
from enum import auto, Enum, unique
import numpy as np
from pathlib import Path

Categories = set()

timings_dict = {}


def wrap(f, category):
    Categories.add(category)

    @functools.wraps(f)
    def decor(*args, **kwargs):
        if category in timings_dict:
            t_start = time.time()
            res = f(*args, **kwargs)
            timings_dict[category].append(time.time() - t_start)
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
        timings_dict[cat] = []


def time_category(category_lst):
    for cat in np.atleast_1d(category_lst).tolist():
        timings_dict[cat] = []


def reset():
    for cat in timings_dict:
        timings_dict[cat] = []


def fmt_timings(td=timings_dict):
    if td:
        keys, values = zip(*[(k, v) for k, v in td.items() if v])
        t = [np.sum(v) for v in values]
        return "\n".join(
            [f'{keys[i]}: {len(values[i])} calls in {t[i]:.1f}s, {np.min(values[i]):.4f}-{np.max(values[i]):.4f}s per call' for i in np.argsort(t)])


def save(filename="timings.json"):
    Path(filename).write_text(str(timings_dict))


def load(filename='timings.json'):
    return eval(Path(filename).read_text())
