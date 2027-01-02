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


@pytest.fixture(autouse=True, scope="module")
def _sabes_page_reruns_with_its_gain_model(request):
    """AppTest of Streamlit 1.54 takes the value of a segmented control for a list.

    The SABES bar has a single-select one (D43), so every second run of the page would
    fail. Send the index that the browser sends."""
    if not request.module.__name__.startswith(("test_sabes_", "test_ui_rubidium")):
        yield
        return
    from streamlit.testing.v1.element_tree import ButtonGroup

    def indices(widget):
        values = widget.value if isinstance(widget.value, list) else [widget.value]
        return [widget.options.index(widget.format_func(v)) for v in values if v is not None]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ButtonGroup, "indices", property(indices))
        yield
