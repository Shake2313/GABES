"""Shared isolation for the whole test suite."""
import sys

import pytest


@pytest.fixture(autouse=True)
def _keep_main_module():
    """Streamlit's AppTest leaves its script as ``__main__``.

    Spawned worker processes re-run the parent's ``__main__``, so a later test
    in the same process that starts workers would run that script instead.
    """
    main = sys.modules["__main__"]
    yield
    sys.modules["__main__"] = main
