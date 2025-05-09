import time
from dynamiks.utils import timing
from dynamiks.utils.timing import time_as
from py_wake.utils.profiling import timeit
from dynamiks.utils.test_utils import npt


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
            test_timing()
            break
        except AssertionError as e:
            if i < 5:
                print(f"Assertion failed ({e}). Trying again {i+1}")
            else:
                raise

    # print(f"{t_no_timing:.3f}, {t_timing_disabled:.3f}, {t_timing_enabled:.3}")
    # print(timing.fmt_timings())
    assert timing.timings_dict['time_a'][0] == 100
    assert timing.timings_dict['Time B'][0] == 100
    assert timing.timings_dict['time_a'][1] < 0.19  # at most 0.09s overhead for function call
    assert timing.timings_dict['Time B'][1] < 0.29  # at most 0.09s overhead for function call

    timing.reset()
    for k, (n, t) in timing.timings_dict.items():
        assert n == t == 0, k

    timing.fmt_timings()

    #timeit(time_a, line_profile=True, verbose=1)()
