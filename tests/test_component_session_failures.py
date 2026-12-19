"""A component mount failure stays in its own session (DAG R19a)."""
import logging

import pytest

from gabes_ui import component_runtime, liveplot, scrub


class Session:
    """Stand-in for one browser session's st.session_state."""

    def __init__(self):
        self.session_state = {}


@pytest.fixture
def sessions(monkeypatch):
    current = {"session": Session()}
    monkeypatch.setattr(component_runtime, "_session_state", lambda: current["session"].session_state)
    monkeypatch.setattr(scrub, "st", current["session"])
    monkeypatch.setattr(scrub, "_MOUNTABLE", True)

    def switch(session):
        current["session"] = session
        monkeypatch.setattr(scrub, "st", session)
    return switch


def _field(key="knob"):
    return scrub.scrub_field(None, key=key, label="Knob", value=1.0, vmin=0.0, vmax=2.0, step=0.1)


def test_one_session_failure_leaves_other_sessions_mounting(sessions, monkeypatch, caplog):
    calls = []
    broken = {"value": True}

    def component(**kwargs):
        calls.append(kwargs["key"])
        if broken["value"]:
            raise TypeError("stubbed component manager")
    monkeypatch.setattr(scrub, "_COMPONENT", component)
    monkeypatch.setattr(scrub, "_fallback", lambda *args, **kwargs: "fallback")
    a, b = Session(), Session()
    sessions(a)
    with caplog.at_level(logging.WARNING):
        assert _field() == "fallback"
    assert "TypeError: stubbed component manager" in caplog.text     # the real exception
    record = component_runtime.component_mount_failure(scrub.COMPONENT_NAME)
    assert record == dict(error_type="TypeError", error="stubbed component manager", count=1)
    assert not scrub.available()
    assert _field() == "fallback" and len(calls) == 1                # no retry storm in A
    broken["value"] = False
    sessions(b)
    assert scrub.available()
    assert _field() == 1.0 and len(calls) == 2                       # B mounts normally
    sessions(a)
    assert _field() == "fallback" and len(calls) == 2                # A still falls back
    component_runtime.retry_component_mount(scrub.COMPONENT_NAME)
    assert _field() == 1.0 and len(calls) == 3                       # retry mounts again


def test_live_plot_failure_is_per_session(monkeypatch):
    first, second = {}, {}
    state = {"value": first}
    monkeypatch.setattr(component_runtime, "_session_state", lambda: state["value"])
    monkeypatch.setattr(liveplot, "_MOUNTABLE", True)
    component_runtime.record_component_mount_failure(liveplot.COMPONENT_NAME, TypeError("stub"))
    assert liveplot.render_live_plot(None, "fwm") is False             # returns before drawing
    state["value"] = second
    assert not component_runtime.component_mount_failed(liveplot.COMPONENT_NAME)
    assert component_runtime.component_mount_failed(liveplot.COMPONENT_NAME, state=first)


def test_failure_records_count_and_retry():
    state = {}
    for n in (1, 2):
        record = component_runtime.record_component_mount_failure("x", ValueError("bad"), state=state)
        assert record["count"] == n
    component_runtime.retry_component_mount("x", state=state)
    assert component_runtime.component_mount_failure("x", state=state) is None
    assert not component_runtime.component_mount_failed("x", state=state)
