

def is_notebook():
    try:
        from IPython import get_ipython
        assert 'IPKernelApp' in get_ipython().config
        return True  # pragma: no cover
    except (ModuleNotFoundError, AttributeError, AssertionError):
        return False
