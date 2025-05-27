import time
from dynamiks.utils import timing
from dynamiks.utils.timing import time_as
from dynamiks.utils.test_utils import npt
import numpy as np


def test_timings():
    @time_as
    def time_a():
        time.sleep(0.001)

    @time_as('Time B')
    def time_b():
        time.sleep(0.002)

    def a():
        time.sleep(0.001)

    def b():
        time.sleep(0.002)

    def test_timing():
        N = 100
        t = time.time()
        for _ in range(N):
            a()
            b()
        t_no_timing = time.time() - t

        t = time.time()
        for _ in range(N):
            time_a()
            time_b()
        t_timing_disabled = time.time() - t
        timing.time_category(['time_a', 'Time B'])

        t = time.time()
        for _ in range(N):
            time_a()
            time_b()
        t_timing_enabled = time.time() - t
        npt.assert_allclose(t_timing_disabled, t_no_timing, rtol=0.02, err_msg='timing_disabled')
        npt.assert_allclose(t_timing_enabled, t_no_timing, rtol=0.05, err_msg='timing_enabled')

    for i in range(10):
        try:
            timing.reset()
            test_timing()
            if i > 0:
                break
        except AssertionError as e:
            if i < 5:
                print(f"Assertion failed ({e}). Trying again {i+1}")
            else:
                raise

    # print(f"{t_no_timing:.3f}, {t_timing_disabled:.3f}, {t_timing_enabled:.3}")
    # print(timing.fmt_timings())
    assert len(timing.timings_dict['time_a']) == 100
    assert len(timing.timings_dict['Time B']) == 100
    assert np.mean(timing.timings_dict['time_a']) < 0.19  # at most 0.09s overhead for function call
    assert np.mean(timing.timings_dict['Time B']) < 0.29  # at most 0.09s overhead for function call

    s_ref = timing.fmt_timings()
    timing.save()
    timing.reset()
    for t_lst in timing.timings_dict.values():
        assert len(t_lst) == 0

    assert s_ref == timing.fmt_timings(timing.load())
    #timeit(time_a, line_profile=True, verbose=1)()
