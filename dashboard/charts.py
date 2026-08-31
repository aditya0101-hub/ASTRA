"""
dashboard/charts.py
===================
All Plotly chart builder functions used by the Streamlit dashboard.
Each function receives data objects and returns a go.Figure.
No Streamlit calls here — pure chart construction.
"""

import statistics
from collections import defaultdict
from typing import List, Dict

import plotly.graph_objects as go

from core.data_models import FrameData, SessionStats, GateScore
from config.settings  import EXTREME_TILT_THRESHOLD


# ── Shared layout ─────────────────────────────────────────────────────────────

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#f1f8f1",
    font=dict(family="Rajdhani", color="#2a5a2a", size=12),
    margin=dict(l=40, r=20, t=30, b=40),
)
AXIS = dict(gridcolor="#b2dfdb", showline=False, zeroline=False)


# ── Individual chart functions ────────────────────────────────────────────────

def chart_motion(frames: List[FrameData],
                 lap_scores: Dict[int, SessionStats]) -> go.Figure:
    """Motion over time with lap shading and spike markers."""
    times   = [f.timestamp for f in frames]
    motions = [f.motion    for f in frames]
    m_mean  = statistics.mean(motions)
    m_std   = statistics.stdev(motions) if len(motions) > 1 else 1
    spike_y = [m if m > m_mean + 2 * m_std else None for m in motions]

    fig = go.Figure()

    # Lap background shading
    lap_colors = ["rgba(200,230,201,0.25)", "rgba(178,235,242,0.25)",
                  "rgba(255,249,196,0.25)", "rgba(225,190,231,0.25)"]
    if lap_scores:
        by_lap = defaultdict(list)
        for f in frames:
            by_lap[f.lap_number].append(f)
        for i, (ln, lf) in enumerate(sorted(by_lap.items())):
            if len(lf) < 2:
                continue
            fig.add_vrect(
                x0=lf[0].timestamp, x1=lf[-1].timestamp,
                fillcolor=lap_colors[i % len(lap_colors)],
                opacity=1.0, layer="below", line_width=0,
                annotation_text=f"Lap {ln}",
                annotation_position="top left",
                annotation_font=dict(color="#2e7d32", size=10),
            )

    fig.add_trace(go.Scatter(
        x=times, y=motions, mode="lines",
        line=dict(color="#2979ff", width=1.5),
        fill="tozeroy", fillcolor="rgba(41,121,255,0.07)",
        name="Motion",
        hovertemplate="<b>%{x:.1f}s</b><br>Motion: %{y:.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=times, y=spike_y, mode="markers",
        marker=dict(color="#ff9100", size=7, symbol="diamond"),
        name="Spikes",
        hovertemplate="<b>%{x:.1f}s</b><br>⚡ Spike: %{y:.1f}<extra></extra>",
    ))
    fig.add_hline(y=m_mean,
                  line=dict(color="rgba(0,0,0,0.15)", dash="dot", width=1))
    fig.update_layout(
        **CHART_LAYOUT, height=240,
        xaxis=dict(**AXIS, title="Time (seconds)"),
        yaxis=dict(**AXIS, title="Motion Score"),
        title=dict(text="Motion Over Time  (lap bands shaded)",
                   font=dict(color="#5b9bd5", size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#2a5a2a")),
    )
    return fig


def chart_tilt(frames: List[FrameData]) -> go.Figure:
    """Bank angle proxy over time with extreme-tilt threshold line."""
    times = [f.timestamp for f in frames]
    tilts = [f.tilt      for f in frames]
    fig   = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=tilts, mode="lines",
        line=dict(color="#ab47bc", width=1.5),
        fill="tozeroy", fillcolor="rgba(171,71,188,0.07)",
        name="Bank Angle",
        hovertemplate="<b>%{x:.1f}s</b><br>Tilt: %{y:.1f}<extra></extra>",
    ))
    fig.add_hline(
        y=EXTREME_TILT_THRESHOLD,
        line=dict(color="rgba(255,82,82,0.27)", dash="dash", width=1.5),
        annotation_text="Extreme threshold",
        annotation_font=dict(color="#ff5252", size=10),
    )
    fig.update_layout(
        **CHART_LAYOUT, height=220,
        xaxis=dict(**AXIS, title="Time (seconds)"),
        yaxis=dict(**AXIS, title="Tilt Asymmetry"),
        title=dict(text="Bank Angle Proxy",
                   font=dict(color="#ab47bc", size=13)),
    )
    return fig


def chart_gate_cleanliness(gate_scores: Dict[int, GateScore]) -> go.Figure:
    """Bar chart — one bar per gate, colour-coded by cleanliness."""
    if not gate_scores:
        return go.Figure()
    gids   = sorted(gate_scores.keys())
    scores = [gate_scores[g].cleanliness for g in gids]
    colors = [("#e53935" if s < 40 else
               "#ffa726" if s < 65 else
               "#66bb6a") for s in scores]
    fig = go.Figure(go.Bar(
        x=[f"Gate {g}" for g in gids], y=scores,
        marker_color=colors,
        text=[f"{s:.0f}" for s in scores], textposition="outside",
        hovertemplate=(
            "<b>Gate %{x}</b><br>Cleanliness: %{y:.0f}/100<extra></extra>"
        ),
    ))
    fig.update_layout(
        **CHART_LAYOUT, height=280,
        xaxis=dict(**AXIS, title="Gate"),
        yaxis=dict(**AXIS, title="Cleanliness Score", range=[0, 115]),
        title=dict(
            text="Gate Cleanliness  (green ≥65  ·  orange 40-64  ·  red <40)",
            font=dict(color="#2e7d32", size=13),
        ),
    )
    return fig


def chart_lap_comparison(lap_scores: Dict[int, SessionStats]) -> go.Figure:
    """Grouped bar comparing sub-score percentages across laps."""
    if len(lap_scores) < 2:
        return go.Figure()
    laps   = sorted(lap_scores.keys())
    cats   = ["Smoothness", "Control", "Gate Eng.", "Consistency"]
    maxpts = [40, 50, 50, 10]
    colors = ["#2979ff", "#ab47bc", "#00e676", "#ffa726"]
    fig    = go.Figure()
    for cat, mx, col in zip(cats, maxpts, colors):
        vals = []
        for ln in laps:
            ls = lap_scores[ln]
            if cat == "Smoothness":   vals.append(getattr(ls,'smoothness_score',0) / mx * 100)
            elif cat == "Control":    vals.append(getattr(ls,'control_score',0) / mx * 100)
            elif cat == "Gate Eng.":  vals.append(getattr(ls,'gate_score',0) / mx * 100)
            else:                     vals.append(ls.consistency_score/ mx * 100)
        fig.add_trace(go.Bar(
            name=cat, x=[f"Lap {ln}" for ln in laps], y=vals,
            marker_color=col,
            hovertemplate=f"<b>{cat}</b><br>%{{x}}: %{{y:.0f}}%<extra></extra>",
        ))
    fig.update_layout(
        **CHART_LAYOUT, height=280, barmode="group",
        xaxis=dict(**AXIS, title="Lap"),
        yaxis=dict(**AXIS, title="Score %", range=[0, 115]),
        title=dict(text="Sub-score Comparison Across Laps",
                   font=dict(color="#2979ff", size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#2a5a2a")),
    )
    return fig


def chart_gates(frames: List[FrameData]) -> go.Figure:
    """Gate proximity bar chart (peaks = gate passes)."""
    times  = [f.timestamp  for f in frames]
    reds   = [f.red_pixels for f in frames]
    colors = ["#00e676" if r > 8000 else "#2a3e58" for r in reds]
    fig    = go.Figure(go.Bar(
        x=times, y=reds, marker_color=colors, name="Gate Pixels",
        hovertemplate="<b>%{x:.1f}s</b><br>Gate px: %{y:,}<extra></extra>",
    ))
    fig.add_hline(y=8000,
                  line=dict(color="rgba(0,230,118,0.27)",
                             dash="dot", width=1.5),
                  annotation_text="Gate threshold",
                  annotation_font=dict(color="#00e676", size=10))
    fig.update_layout(
        **CHART_LAYOUT, height=220, bargap=0.05,
        xaxis=dict(**AXIS, title="Time (seconds)"),
        yaxis=dict(**AXIS, title="Red Pixel Count"),
        title=dict(text="Gate Proximity  (peaks = gate passes)",
                   font=dict(color="#00e676", size=13)),
    )
    return fig


def chart_sharpness(frames: List[FrameData]) -> go.Figure:
    times = [f.timestamp for f in frames]
    sharp = [f.sharpness for f in frames]
    fig   = go.Figure(go.Scatter(
        x=times, y=sharp, mode="lines",
        line=dict(color="#ffa726", width=1.5),
        fill="tozeroy", fillcolor="rgba(255,167,38,0.07)",
        name="Sharpness",
        hovertemplate="<b>%{x:.1f}s</b><br>Sharpness: %{y:.0f}<extra></extra>",
    ))
    fig.update_layout(
        **CHART_LAYOUT, height=220,
        xaxis=dict(**AXIS, title="Time (seconds)"),
        yaxis=dict(**AXIS, title="Laplacian Variance"),
        title=dict(text="Frame Sharpness  (drops = crashes or impacts)",
                   font=dict(color="#ffa726", size=13)),
    )
    return fig


def chart_throttle(frames: List[FrameData]) -> go.Figure:
    """Throttle position over time — only rendered when controller data present."""
    times    = [f.timestamp for f in frames if f.throttle is not None]
    throttle = [f.throttle  for f in frames if f.throttle is not None]
    if not times:
        return go.Figure()
    fig = go.Figure(go.Scatter(
        x=times, y=throttle, mode="lines",
        line=dict(color="#00c853", width=1.5),
        fill="tozeroy", fillcolor="rgba(0,200,83,0.07)",
        name="Throttle",
        hovertemplate="<b>%{x:.1f}s</b><br>Throttle: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0.7, line=dict(color="rgba(0,200,83,0.3)",
                                    dash="dot", width=1),
                  annotation_text="Ideal cruise (0.70)",
                  annotation_font=dict(color="#00c853", size=10))
    fig.update_layout(
        **CHART_LAYOUT, height=220,
        xaxis=dict(**AXIS, title="Time (seconds)"),
        yaxis=dict(**AXIS, title="Throttle Position (-1 to 1)"),
        title=dict(text="Throttle Over Time  (controller data)",
                   font=dict(color="#00c853", size=13)),
    )
    return fig


def chart_stick_rates(frames: List[FrameData]) -> go.Figure:
    """Roll, pitch, yaw rate over time — controller mode only."""
    times = [f.timestamp  for f in frames if f.roll_rate is not None]
    roll  = [f.roll_rate  for f in frames if f.roll_rate  is not None]
    pitch = [f.pitch_rate for f in frames if f.pitch_rate is not None]
    yaw   = [f.yaw_rate   for f in frames if f.yaw_rate   is not None]
    if not times:
        return go.Figure()
    fig = go.Figure()
    for vals, name, color in [
        (roll,  "Roll Rate",  "#2979ff"),
        (pitch, "Pitch Rate", "#ab47bc"),
        (yaw,   "Yaw Rate",   "#ffa726"),
    ]:
        fig.add_trace(go.Scatter(
            x=times, y=vals, mode="lines",
            line=dict(color=color, width=1.2), name=name,
            hovertemplate=f"<b>%{{x:.1f}}s</b><br>{name}: %{{y:.3f}}<extra></extra>",
        ))
    fig.add_hline(y=0.5,
                  line=dict(color="rgba(255,82,82,0.3)", dash="dash", width=1),
                  annotation_text="Spike threshold",
                  annotation_font=dict(color="#ff5252", size=10))
    fig.update_layout(
        **CHART_LAYOUT, height=220,
        xaxis=dict(**AXIS, title="Time (seconds)"),
        yaxis=dict(**AXIS, title="Rate of Change"),
        title=dict(text="Stick Input Rates  (controller data)",
                   font=dict(color="#2979ff", size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#2a5a2a")),
    )
    return fig


def chart_radar(stats: SessionStats) -> go.Figure:
    # Radar shows the four per-axis control quality scores — Throttle,
    # Roll, Pitch, Yaw — as percentages, using the IDENTICAL values
    # computed by the technique tile functions (score_throttle_management,
    # analyse_roll_technique, score_pitch_control, score_yaw_discipline
    # in controller/features.py), each of which calls _compute_penalties()
    # — the same shared helper used by compute_controller_control_score().
    # This guarantees the radar and the per-axis technique tiles always
    # show the same numbers and cannot contradict each other.
    #
    # Each value is 1 − axis_penalty, converted to a 0-100% scale:
    #   100% = no penalty on that axis (expert-level)
    #     0% = full penalty (maximum measured problem on that axis)
    #
    # When no controller CSV was uploaded the four tile values are None;
    # in that case the radar is not shown (the caller in run_dashboard.py
    # only renders the chart if controller data is available).
    def _pct(field: str) -> float:
        v = getattr(stats, field, None)
        return round(float(v) * 100, 1) if v is not None else 0.0

    cats = ["Throttle", "Roll", "Pitch", "Yaw"]
    vals = [
        _pct("throttle_management"),
        _pct("roll_technique"),
        _pct("pitch_control"),
        _pct("yaw_discipline"),
    ]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]],
        fill="toself", fillcolor="rgba(0,230,118,0.15)",
        line=dict(color="#00e676", width=2),
        marker=dict(color="#00e676", size=7),
        hovertemplate="%{theta}: %{r:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        polar=dict(
            bgcolor="rgba(21,42,29,0.85)",
            radialaxis=dict(
                visible=True, range=[0, 100],
                gridcolor="#2f5540",
                tickfont=dict(color="#a8c9b4", size=10),
                ticksuffix="%",
            ),
            angularaxis=dict(
                gridcolor="#2f5540",
                tickfont=dict(color="#00e676", size=14, family="Rajdhani"),
            ),
        ),
        margin=dict(l=50, r=50, t=50, b=50),
        height=340, showlegend=False,
    )
    return fig


def chart_score_gauge(score: float) -> go.Figure:
    color = ("#00e676" if score >= 80 else
             "#69f0ae" if score >= 70 else
             "#ffd740" if score >= 60 else
             "#ff9100" if score >= 50 else "#ff5252")
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number=dict(font=dict(size=52, family="Orbitron", color=color)),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor="#3a5070",
                      tickfont=dict(color="#2e7d32", size=10)),
            bar=dict(color=color, thickness=0.25),
            bgcolor="#f1f8f1", bordercolor="#81c784", borderwidth=1,
            steps=[
                dict(range=[0,  40], color="#ffcdd2"),
                dict(range=[40, 60], color="#fff9c4"),
                dict(range=[60, 80], color="#dcedc8"),
                dict(range=[80,100], color="#c8e6c9"),
            ],
            threshold=dict(line=dict(color=color, width=3),
                           thickness=0.75, value=score),
        ),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Rajdhani", color="#8baac8"),
        margin=dict(l=20, r=20, t=20, b=10), height=260,
    )
    return fig
