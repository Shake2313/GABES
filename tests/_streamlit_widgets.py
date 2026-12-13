"""Real AppTest events across Streamlit's index and label wire formats."""


_UNCHANGED = object()


def run_segmented(app, selection=_UNCHANGED):
    """Select an index or label, clear with None, or keep the current value."""
    from streamlit.proto.WidgetStates_pb2 import WidgetState, WidgetStates
    from streamlit.testing.v1.element_tree import get_widget_state

    states = WidgetStates()
    for node in app._tree:
        if node.type == "button_group":
            state = WidgetState(id=node.id)
            value = node.value if selection is _UNCHANGED else selection
            labels = [option.content for option in node.proto.options]
            indices = [] if value is None else [value if isinstance(value, int) else labels.index(value)]
            # Current ButtonGroup exposes strings and sends formatted labels.
            # Older AppTest exposes option protos and the browser sends indices.
            if isinstance(node.options[0], str):
                state.string_array_value.data[:] = [labels[i] for i in indices]
            else:
                state.int_array_value.data[:] = indices
        else:
            state = get_widget_state(node)
        if state is not None:
            states.widgets.append(state)
    return app._run(states)


def vega_charts(app):
    """The element tag changed while the Vega-Lite spec stayed on the proto."""
    return app.get("vega_lite_chart") or app.get("arrow_vega_lite_chart")
