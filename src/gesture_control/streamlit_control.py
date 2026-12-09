import logging
from pathlib import Path

import streamlit as st

from .session import ControlSession


_KEY = "gesture_control_enabled"
_SESSION = "gesture_control_session"
_scroll_listener = st.components.v2.component(
    "gesture_scroll_listener",
    js=Path(__file__).with_name("scroll.js").read_text(encoding="utf-8"),
)


def _stop():
    session = st.session_state.pop(_SESSION, None)
    if session is not None:
        session.close()
    st.session_state[_KEY] = False


def _on_toggle():
    if not st.session_state[_KEY]:
        _stop()
        return

    try:
        st.session_state[_SESSION] = ControlSession()
    except (OSError, RuntimeError) as error:
        logging.getLogger(__name__).warning("Could not start gesture control: %s", error)
        _stop()


def control_switch():
    if st.toggle("手势控制", key=_KEY, on_change=_on_toggle):
        _scroll_listener(
            key="gesture_scroll_listener",
            data=st.session_state[_SESSION].url,
            on_disconnected_change=_stop,
        )
