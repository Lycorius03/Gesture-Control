import sys
from pathlib import Path

import streamlit as st


HERE = Path(__file__).resolve().parent
SOURCE = str(HERE.parent / "src")
if SOURCE not in sys.path:
    sys.path.insert(0, SOURCE)

from gesture_control.streamlit_control import control_switch


st.set_page_config(page_title="动态手势识别系统", page_icon=":material/gesture:", layout="wide")
st.html(HERE / "style.css")
st.logo(str(HERE / "brand.svg"), size="large")
control_switch()
st.navigation([
    st.Page("overview.py", title="项目概览", default=True),
    st.Page("methodology.py", title="模型与方法", url_path="methodology"),
    st.Page("results.py", title="实验结果", url_path="results"),
], position="top").run()
