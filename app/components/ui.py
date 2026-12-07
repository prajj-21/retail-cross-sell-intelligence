"""Shared UI components: theme, header, KPI tiles, status badges, chart styling."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Validated categorical order (dataviz reference palette, light mode). Assigned in fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#eaf2fc", "#b9d4f5", "#7fb0ec", "#4a8fe3", "#257de0", "#1b5fae", "#123f75"]   # one hue, light -> dark
DIVERGING = ["#257de0", "#9fc3ee", "#e8e8e8", "#f8b48f", "#f47230"]
STATUS = {"PASS": ("#0f7b2e", "#e7f4ea", "Pass"), "OK": ("#0f7b2e", "#e7f4ea", "OK"),
          "SUCCEEDED": ("#0f7b2e", "#e7f4ea", "Succeeded"), "WARN": ("#8a5a00", "#fdf3dc", "Warning"),
          "FAIL": ("#b3261e", "#fbe9e8", "Fail"), "FAILED": ("#b3261e", "#fbe9e8", "Failed"),
          "ALERT": ("#b3261e", "#fbe9e8", "Alert"), "NOT_EVALUATED": ("#555555", "#efefef", "Not evaluated")}
STATUS_ICON = {"PASS": "✓", "OK": "✓", "SUCCEEDED": "✓", "WARN": "!", "FAIL": "✕", "FAILED": "✕", "ALERT": "✕",
               "NOT_EVALUATED": "–"}

CSS = """
<style>
:root { --ink:#191919; --ink-2:#5c5c5c; --line:#e4e4e4; --surface:#ffffff; --panel:#f7f8fa; --accent:#257de0; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }
h1, h2, h3 { letter-spacing: -0.01em; color: var(--ink); }
.rcsi-header { border-bottom: 1px solid var(--line); padding-bottom: .8rem; margin-bottom: 1.2rem; }
.rcsi-header .eyebrow { font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; color: var(--ink-2); }
.rcsi-header h1 { font-size: 1.75rem; margin: .15rem 0 .2rem 0; font-weight: 650; }
.rcsi-header p { color: var(--ink-2); margin: 0; font-size: .95rem; }
.kpi { border: 1px solid var(--line); border-radius: 8px; padding: .85rem 1rem; background: var(--surface); height: 100%; }
.kpi .label { font-size: .78rem; color: var(--ink-2); margin-bottom: .25rem; }
.kpi .value { font-size: 1.55rem; font-weight: 640; color: var(--ink); line-height: 1.15; font-variant-numeric: tabular-nums; }
.kpi .sub { font-size: .76rem; color: var(--ink-2); margin-top: .2rem; }
.badge { display:inline-block; padding: .12rem .5rem; border-radius: 999px; font-size: .75rem; font-weight: 600; }
.note { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: .7rem .9rem;
        font-size: .86rem; color: var(--ink-2); }
.flow { display:flex; gap:.4rem; flex-wrap: wrap; align-items:center; margin:.3rem 0 .6rem 0; }
.flow .step { border:1px solid var(--line); border-radius:6px; padding:.35rem .6rem; font-size:.8rem; background:var(--surface); }
.flow .step.done { border-color:#9cc9a9; background:#f1f9f3; }
.flow .step.todo { color:#999; }
.flow .arrow { color:#aaa; font-size:.8rem; }
.rec-card { border:1px solid var(--line); border-radius:8px; padding:.75rem .9rem; margin-bottom:.55rem; background:var(--surface); }
.rec-card .rank { font-size:.75rem; color:var(--ink-2); }
.rec-card .name { font-weight:620; font-size:.98rem; }
.rec-card .meta { font-size:.8rem; color:var(--ink-2); }
.rec-card .why { font-size:.85rem; margin-top:.35rem; }
footer, #MainMenu { visibility: hidden; }
</style>
"""

DISCLAIMER = ("Independent internal proof of concept using synthetic data only. No client data, branding or "
              "credentials are used. Model results on synthetic data do not establish real-world effectiveness.")


def _register_template():
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=12, color="#191919"),
        colorway=SERIES, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        margin=dict(l=10, r=10, t=72, b=48), title=dict(font=dict(size=14), x=0, xanchor="left", y=0.98, yanchor="top"),
        xaxis=dict(showgrid=False, linecolor="#cfcfcf", ticks="outside", tickcolor="#cfcfcf"),
        yaxis=dict(gridcolor="#eeeeee", zeroline=False, linecolor="#cfcfcf"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#cfcfcf", font=dict(color="#191919")),
        bargap=0.25)
    pio.templates["rcsi"] = tpl
    pio.templates.default = "rcsi"


_register_template()   # at import, so every page works standalone


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow: str, title: str, subtitle: str = ""):
    st.markdown(f"<div class='rcsi-header'><div class='eyebrow'>{eyebrow}</div><h1>{title}</h1>"
                f"<p>{subtitle}</p></div>", unsafe_allow_html=True)


def kpi(col, label: str, value, sub: str = ""):
    col.markdown(f"<div class='kpi'><div class='label'>{label}</div><div class='value'>{value}</div>"
                 f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def badge(status: str) -> str:
    fg, bg, label = STATUS.get(str(status).upper(), ("#555", "#efefef", str(status)))
    icon = STATUS_ICON.get(str(status).upper(), "")
    return f"<span class='badge' style='color:{fg};background:{bg}'>{icon} {label}</span>"


def status_text(status: str) -> str:
    """Plain-text status with icon (for st.dataframe cells, where HTML badges cannot render)."""
    _, _, label = STATUS.get(str(status).upper(), ("", "", str(status)))
    return f"{STATUS_ICON.get(str(status).upper(), '')} {label}".strip()


def note(text: str):
    st.markdown(f"<div class='note'>{text}</div>", unsafe_allow_html=True)


def empty_state(what: str, how: str = "python -m rcsi.pipeline --config demo --job all"):
    st.info(f"No {what} available yet. Run the pipeline to produce it:\n\n`{how}`")


def fmt_int(v) -> str:
    try:
        return f"{int(float(v)):,}"
    except (TypeError, ValueError):
        return str(v)


def fmt_money(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"₹{v / 1e7:,.2f} Cr" if v >= 1e7 else (f"₹{v / 1e5:,.1f} L" if v >= 1e5 else f"₹{v:,.0f}")


def style_fig(fig, height: int = 340, title: str | None = None):
    fig.update_layout(height=height, template="rcsi", legend_title_text="")
    if title:
        fig.update_layout(title_text=title)
    return fig


def flow(steps: list[tuple[str, bool]]):
    parts = []
    for i, (label, done) in enumerate(steps):
        parts.append(f"<span class='step {'done' if done else 'todo'}'>{'✓ ' if done else ''}{label}</span>")
        if i < len(steps) - 1:
            parts.append("<span class='arrow'>→</span>")
    st.markdown(f"<div class='flow'>{''.join(parts)}</div>", unsafe_allow_html=True)
