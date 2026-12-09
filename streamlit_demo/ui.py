import plotly.graph_objects as go
import streamlit as st

from data import MODELS


BLUE = "#2563EB"
GRID = "#E2E8F0"
COLORS = dict(zip(MODELS, ("#64748B", BLUE, "#E69A36")))
DASHES = dict(zip(MODELS, ("solid", "solid", "dash")))


def metrics(items):
    with st.container(key="kpi"):
        for col, (title, value, note) in zip(st.columns(len(items), gap="small"), items):
            if title == "F1 Improvement" and float(value.split()[0]):
                tone = "positive" if value.startswith("+") else "negative"
                col = col.container(key=f"kpi-{tone}")
            col.metric(title, value, border=True, help=note)


def card(key):
    return st.container(border=True, key=f"card-{key}")


def chart(fig, title, *, x=None, y=None, height=310, percent=False, key=None, help=None):
    fig.update_layout(
        height=height, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Microsoft YaHei UI, sans-serif", size=13, color="#334155"),
        margin=dict(l=8, r=8, t=12, b=12), bargap=0.28,
        legend=dict(orientation="h", y=1.03, x=0, yanchor="bottom", font=dict(size=12)),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color="#172033"),
    )
    fig.update_xaxes(title_text=x, title_standoff=12, gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    fig.update_yaxes(title_text=y, title_standoff=12, gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    if percent:
        fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
    with card(key or title):
        st.markdown(f"### {title}", help=help)
        st.plotly_chart(fig, key=key or title, theme=None, width="stretch",
                        config={"displaylogo": False, "scrollZoom": False})


def bars(frame, x, y, *, number=".3f", models=MODELS):
    fig = go.Figure()
    for model, name in models.items():
        rows = frame[frame.model == model]
        if not rows.empty:
            fig.add_bar(x=rows[x], y=rows[y], name=name, marker_color=COLORS[model],
                        hovertemplate=f"%{{x}} · %{{y:{number}}}<extra>{name}</extra>")
    return fig.update_layout(barmode="group")
