# app/stress_dashboard.py
import os
import sys
import socket
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc
from dash.dependencies import Input, Output, State
from scipy.stats import gaussian_kde

# --- Make app.utils importable regardless of how the app is run ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.utils import predict_stress


# ----------------------------------
# 🧩 Helper — Auto Port Finder
# ----------------------------------
def get_available_port(start=8050, max_attempts=20):
    for p in range(start, start + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("localhost", p)) != 0:
                return p
    return start


# ----------------------------------
# 📂 Load Dataset
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "StressLevelDataset.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
print(f"✅ Loaded dataset with shape: {df.shape}")

# ----------------------------------
# 📊 Basic Stats
# ----------------------------------
avg_stress = float(df["stress_level"].mean())
high_stress = float((df["stress_level"] > df["stress_level"].median()).mean() * 100)
max_stress = int(df["stress_level"].max())
min_stress = int(df["stress_level"].min())

# ----------------------------------
# 🎨 Dashboard App
# ----------------------------------
app = Dash(__name__, title="Stress Visualization Dashboard")
port = get_available_port()

# KPI gradient backgrounds
kpi_colors = [
    "linear-gradient(135deg, #ff9a9e 0%, #fad0c4 100%)",
    "linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%)",
    "linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%)",
    "linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%)",
]

# Shared sizes to keep page from scrolling
H_SMALL = "260px"
H_MED = "280px"

# Tab styles
tabs_style = {
    "height": "46px",
    "border": "0",
    "backgroundColor": "#0a0a0a",
}
tab_style = {
    "padding": "10px 16px",
    "fontFamily": "'Segoe UI', Roboto, Arial, sans-serif",
    "fontWeight": "600",
    "fontSize": "16px",
    "borderRadius": "10px 10px 0 0",
    "backgroundColor": "#141414",
    "color": "#bbb",
    "marginRight": "8px",
}
tab_selected_style = {
    "padding": "10px 16px",
    "fontFamily": "'Segoe UI', Roboto, Arial, sans-serif",
    "fontWeight": "800",
    "fontSize": "16px",
    "borderRadius": "10px 10px 0 0",
    "backgroundColor": "#1d1d1d",
    "color": "#FFA500",
    "boxShadow": "0 2px 0 #FFA500 inset",
}

def kpi_card(title: str, value: str, bg: str):
    return html.Div(
        [
            html.Div(title, style={"fontSize": "20px", "fontWeight": 600, "marginBottom": "4px", "opacity": 0.85}),
            html.Div(value, style={"fontSize": "26px", "fontWeight": 800}),
        ],
        style={
            "background": bg, "color": "black", "padding": "10px 12px",
            "borderRadius": "12px", "textAlign": "center",
            "minHeight": "70px", "display": "flex", "flexDirection": "column",
            "justifyContent": "center"
        },
    )

# ---------------------------
# Layout
# ---------------------------
app.layout = html.Div(
    style={
        "backgroundColor": "#0A0A0A", "color": "white",
        "fontFamily": "'Segoe UI', Roboto, Arial, sans-serif",
        "padding": "12px 14px", "overflowX": "hidden", "minHeight": "100vh"
    },
    children=[
        html.H2("Stress Visualization Dashboard",
                style={"textAlign": "center", "color": "#FFA500", "marginTop": 0, "marginBottom": "12px"}),

        # KPI row (compact but larger fonts)
        html.Div(
            [
                kpi_card("Avg Stress", f"{avg_stress:.2f}", kpi_colors[0]),
                kpi_card("High Stress %", f"{high_stress:.1f}%", kpi_colors[1]),
                kpi_card("Max Stress", f"{max_stress}", kpi_colors[2]),
                kpi_card("Min Stress", f"{min_stress}", kpi_colors[3]),
            ],
            style={"display": "grid", "gridTemplateColumns": "repeat(4, 1fr)", "gap": "10px", "marginBottom": "12px"},
        ),

        # Feature picker (centered)
        html.Div(
            [
                html.Label("Select Feature:", style={"fontSize": "14px", "marginRight": "8px"}),
                dcc.Dropdown(
                    id="feature-dropdown",
                    options=[{"label": col, "value": col} for col in df.columns if col != "stress_level"],
                    value="anxiety_level",
                    clearable=False,
                    style={"width": "280px", "color": "#000"},
                ),
            ],
            style={"display": "flex", "justifyContent": "center", "alignItems": "center",
                   "gap": "10px", "marginBottom": "8px"},
        ),

        # Tabs
        dcc.Tabs(
            id="tabs",
            value="tab1",
            children=[
                dcc.Tab(label="📈 Relationships & Distribution", value="tab1",
                        style=tab_style, selected_style=tab_selected_style),
                dcc.Tab(label="📊 Distributions & Prediction", value="tab2",
                        style=tab_style, selected_style=tab_selected_style),
            ],
            style=tabs_style,
        ),

        html.Div(id="tab-content")
    ],
)

# ---------------------------
# Tab Content renderer
# ---------------------------
@app.callback(Output("tab-content", "children"), Input("tabs", "value"))
def render_tab_content(tab):
    if tab == "tab1":
        # 2x2 grid
        grid = html.Div(
            [
                dcc.Graph(id="scatter1", style={"height": "34vh"}),
                dcc.Graph(id="violin-plot", style={"height": "34vh"}),
                dcc.Graph(id="donut-chart", style={"height": "34vh"}),
                dcc.Graph(id="avg-stress-chart", style={"height": "34vh"}),
            ],
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px"},
        )
        return grid

    # tab2
    sliders_panel = html.Div(
        [
            html.H4("🔮 Predict Stress Level", style={"margin": "4px 0 8px 0", "color": "#FFA500"}),
            *[
                html.Div(
                    [
                        html.Label(c.replace("_", " ").title(), style={"fontSize": "12px"}),
                        dcc.Slider(
                            id=f"slider-{c}",
                            min=int(df[c].min()), max=int(df[c].max()),
                            step=1, value=int(df[c].mean()), marks=None
                        ),
                    ],
                    style={"marginBottom": "8px"}
                )
                for c in ["anxiety_level", "self_esteem", "sleep_quality", "depression", "academic_performance"]
            ],
            html.Div(id="prediction-output",
                     style={"marginTop": "6px", "fontWeight": 800, "color": "#00CED1"}),
        ],
        style={
            "backgroundColor": "#161616", "padding": "10px", "borderRadius": "12px",
            "height": H_MED, "overflow": "hidden"
        },
    )

    grid = html.Div(
        [
            dcc.Graph(id="stress-distribution", style={"height": H_MED}),
            sliders_panel,
            dcc.Graph(id="histogram", style={"height": H_SMALL}),
            #dcc.Graph(id="donut-chart-2", style={"height": H_SMALL}),
        ],
        style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px"},
    )
    return grid


# ----------------------------------
# Callbacks — Tab 1 charts
# ----------------------------------
@app.callback(
    [
        Output("scatter1", "figure"),
        Output("violin-plot", "figure"),
        Output("donut-chart", "figure"),
        Output("avg-stress-chart", "figure"),
    ],
    Input("feature-dropdown", "value"),
)
def update_tab1(feature):
    # Scatter
    scatter = px.scatter(
        df, x=feature, y="stress_level", color="stress_level",
        color_continuous_scale="Sunset", title=f"{feature} vs Stress Level",
    )
    scatter.update_traces(marker=dict(size=9, opacity=0.9))
    scatter.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white",
                          margin=dict(l=50, r=20, t=50, b=40))

    # Violin — no legend
    violin = px.violin(
        df, x=feature, y="stress_level", color=feature, points="all",
        box=True, color_discrete_sequence=px.colors.qualitative.Set3
    )
    violin.update_layout(title="Violin Plot", showlegend=False,
                         plot_bgcolor="#222", paper_bgcolor="#111", font_color="white",
                         margin=dict(l=50, r=20, t=50, b=40))

    # Donut (distribution of stress classes)
    level_labels = {0: "Low", 1: "Moderate", 2: "High"}
    df_donut = df.copy()
    df_donut["Label"] = df_donut["stress_level"].map(level_labels)

    # ✅ Total record count to display in center
    total_count = len(df_donut)

    donut = px.pie(
        df_donut,
        names="Label",
        hole=0.48,
        color_discrete_sequence=px.colors.qualitative.Bold,
        title="Stress Level Distribution",
    )

    # ✅ White border, thinner outline
    donut.update_traces(
    textinfo="percent+label",
    marker=dict(line=dict(color='white', width=1)),   # ← thinner border
    )

    # ✅ Center text always shows 100%
    donut.add_annotation(
        x=0.5, y=0.5,
        text="100%",   # ← always display 100%
        showarrow=False,
        font=dict(color="white", size=18, family="Segoe UI")
    )

    donut.update_layout(
        plot_bgcolor="#222",
        paper_bgcolor="#111",
        font_color="white",
        margin=dict(l=10, r=10, t=50, b=10)
    )

    # Avg Stress vs Sleep Quality (red shades)
    avg_df = df.groupby("sleep_quality")["stress_level"].mean().reset_index()
    avg_chart = px.bar(
        avg_df, x="sleep_quality", y="stress_level", color="stress_level",
        color_continuous_scale=["#FFCDD2", "#EF9A9A", "#E57373", "#F44336", "#B71C1C"],
        title="Avg Stress vs Sleep Quality",
    )
    avg_chart.update_traces(width=0.5, marker=dict(line=dict(width=0)))
    avg_chart.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white",
                            margin=dict(l=50, r=20, t=50, b=40))

    return scatter, violin, donut, avg_chart


# ----------------------------------
# Callbacks — Tab 2 charts + prediction
# ----------------------------------
@app.callback(
    [
        Output("stress-distribution", "figure"),
        Output("histogram", "figure"),
        #Output("donut-chart-2", "figure"),
        Output("prediction-output", "children"),
    ],
    [
        Input("feature-dropdown", "value"),
        Input("slider-anxiety_level", "value"),
        Input("slider-self_esteem", "value"),
        Input("slider-sleep_quality", "value"),
        Input("slider-depression", "value"),
        Input("slider-academic_performance", "value"),
    ],
)
def update_tab2(feature, a, s, d, q, p):
    # KDE curve (smooth distribution)
    x_vals = np.linspace(df["stress_level"].min(), df["stress_level"].max(), 200)
    kde = gaussian_kde(df["stress_level"])
    dist = go.Figure(go.Scatter(x=x_vals, y=kde(x_vals), mode="lines", fill="tozeroy",
                                line=dict(width=3)))
    dist.update_layout(
        title="Stress Level KDE Distribution",
        plot_bgcolor="#222", paper_bgcolor="#111", font_color="white",
        margin=dict(l=50, r=20, t=50, b=40)
    )

    # Thick & colorful histogram
    # Histogram with one color per stress level
    hist = px.histogram(df, x="stress_level", nbins=3, title="Stress Level Histogram",
                        color="stress_level",  # ✅ each level gets a different color
                        color_discrete_map={
                            0: "#4CAF50",   # Low  -> Green
                            1: "#FFC107",   # Moderate -> Yellow
                            2: "#F44336"    # High -> Red
                        })

    # ✅ Increase bar thickness by lowering bargap
    hist.update_layout(
        bargap=0.55,   # <-- CHANGE HERE for thickness
        plot_bgcolor="#222", 
        paper_bgcolor="#111",
        font_color="white",
        margin=dict(l=50, r=20, t=50, b=40)
    )

    # Remove black border on bars
    hist.update_traces(marker_line_width=0)

    # ✅ Stronger color palette
    colors = px.colors.qualitative.Bold + px.colors.qualitative.Vivid
    for i, b in enumerate(hist.data):
        b.marker.color = colors[i % len(colors)]

    # A second donut with a different palette for visual variety
    #level_labels = {0: "Low", 1: "Moderate", 2: "High"}
    #d2 = df.copy()
    #d2["Label"] = d2["stress_level"].map(level_labels)
    #donut2 = px.pie(
    #    d2, names="Label", hole=0.45,
    #    color_discrete_sequence=px.colors.qualitative.Safe,  # different palette from Tab 1
    #    title="Class Mix (Alt Palette)",
    #)
    #donut2.update_traces(textinfo="percent+label")
    #donut2.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white",
    #                     margin=dict(l=10, r=10, t=50, b=10))

    # Prediction text
    if None in (a, s, q, d, p):
        pred_text = ""
    else:
        input_dict = {
            "anxiety_level": a, "self_esteem": s, "sleep_quality": q,
            "depression": d, "academic_performance": p
        }
        pred_val = predict_stress(input_dict, df)
        pred_text = f"Predicted Stress Level: {pred_val:.2f}"

    #return dist, hist, donut2, pred_text
    return dist, hist, pred_text


# ----------------------------------
# 🚀 Run App
# ----------------------------------
if __name__ == "__main__":
    passed_port = int(sys.argv[1]) if len(sys.argv) > 1 else port
    print(f"✅ Dashboard running at http://127.0.0.1:{passed_port}")
    app.run(port=passed_port)
