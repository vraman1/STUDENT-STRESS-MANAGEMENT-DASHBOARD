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

# --- Fix import path so app.utils works regardless of how you run it ---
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
avg_stress = df["stress_level"].mean()
high_stress = (df["stress_level"] > df["stress_level"].median()).mean() * 100
max_stress = df["stress_level"].max()
min_stress = df["stress_level"].min()

# ----------------------------------
# 🎨 Dashboard App
# ----------------------------------
app = Dash(__name__, title="Stress Visualization Dashboard")  # ✅ Updated title
port = get_available_port()

kpi_colors = [
    "linear-gradient(135deg, #ff9a9e 0%, #fad0c4 100%)",
    "linear-gradient(135deg, #a1c4fd 0%, #c2e9fb 100%)",
    "linear-gradient(135deg, #fbc2eb 0%, #a6c1ee 100%)",
    "linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%)"
]

app.layout = html.Div(
    style={"backgroundColor": "#0A0A0A", "color": "white", "fontFamily": "Arial", "padding": "15px"},
    children=[
        html.H2("🧠 Stress Visualization Dashboard", style={"textAlign": "center", "color": "#FFA500"}),

        # KPI CARDS
        html.Div([
            html.Div([html.H4("Avg Stress"), html.H2(f"{avg_stress:.2f}")],
                     style={"background": kpi_colors[0], "color": "black", "padding": "15px",
                            "borderRadius": "10px", "textAlign": "center"}),
            html.Div([html.H4("High Stress %"), html.H2(f"{high_stress:.1f}%")],
                     style={"background": kpi_colors[1], "color": "black", "padding": "15px",
                            "borderRadius": "10px", "textAlign": "center"}),
            html.Div([html.H4("Max Stress"), html.H2(f"{max_stress}")],
                     style={"background": kpi_colors[2], "color": "black", "padding": "15px",
                            "borderRadius": "10px", "textAlign": "center"}),
            html.Div([html.H4("Min Stress"), html.H2(f"{min_stress}")],
                     style={"background": kpi_colors[3], "color": "black", "padding": "15px",
                            "borderRadius": "10px", "textAlign": "center"}),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(4, 1fr)", "gap": "12px", "marginBottom": "20px"}),

        # DROPDOWN
        html.Div([
            html.Label("Select Feature:", style={"fontSize": "16px"}),
            dcc.Dropdown(
                id="feature-dropdown",
                options=[{"label": col, "value": col} for col in df.columns if col != "stress_level"],
                value="anxiety_level",
                clearable=False,
                style={"width": "250px", "color": "#000", "margin": "auto"}
            ),
        ], style={"textAlign": "center", "marginBottom": "20px"}),

        # CHARTS GRID
        html.Div([
            dcc.Graph(id="scatter1", style={"height": "350px"}),
            dcc.Graph(id="violin-plot", style={"height": "350px"}),
            dcc.Graph(id="donut-chart", style={"height": "380px"}),
            dcc.Graph(id="avg-stress-chart", style={"height": "350px"}),
            dcc.Graph(id="heatmap", style={"height": "500px"}),
            dcc.Graph(id="stress-distribution", style={"height": "350px"}),
            dcc.Graph(id="stress-trend", style={"height": "350px"})
        ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "15px"}),

        # PREDICTOR
        html.Div([
            html.H3("🔮 Predict Stress Level", style={"textAlign": "center", "color": "#FFA500", "marginBottom": "10px"}),
            html.Div([
                html.Div([
                    html.Label(c),
                    dcc.Slider(id=f"slider-{c}", min=int(df[c].min()), max=int(df[c].max()),
                               step=1, value=int(df[c].mean()), marks=None)
                ]) for c in ["anxiety_level", "self_esteem", "sleep_quality", "depression", "academic_performance"]
            ], style={"display": "grid", "gridTemplateColumns": "repeat(5, 1fr)", "gap": "10px",
                      "backgroundColor": "#1a1a1a", "padding": "10px", "borderRadius": "10px"}),
            html.Div([
                html.Button("Predict", id="predict-btn",
                            style={"backgroundColor": "#FFA500", "color": "black", "border": "none",
                                   "padding": "8px 20px", "borderRadius": "8px", "fontSize": "15px"}),
                html.H4(id="prediction-output", style={"color": "#00CED1", "marginTop": "10px"})
            ], style={"textAlign": "center"})
        ])
    ]
)


# ----------------------------------
# 🔁 CALLBACKS
# ----------------------------------
@app.callback(
    [Output("scatter1", "figure"),
     Output("violin-plot", "figure"),
     Output("donut-chart", "figure"),
     Output("avg-stress-chart", "figure"),
     Output("heatmap", "figure"),
     Output("stress-distribution", "figure"),
     Output("stress-trend", "figure")],
    Input("feature-dropdown", "value")
)
def update_graphs(feature):
    # Scatter Plot
    scatter = px.scatter(df, x=feature, y="stress_level", color="stress_level",
                         color_continuous_scale="Sunset", title=f"{feature} vs Stress Level")
    scatter.update_traces(marker=dict(size=10, opacity=0.85))
    scatter.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white")

    # Violin Plot
    violin = px.violin(df, x=feature, y="stress_level", color=feature,
                       box=True, color_discrete_sequence=px.colors.qualitative.Pastel)
    violin.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white")

    # ✅ Donut Chart (reverted to earlier bright Bold palette)
    level_labels = {0: "Low", 1: "Moderate", 2: "High"}
    df_sorted = df.copy()
    df_sorted["Label"] = df_sorted["stress_level"].map(level_labels)
    donut = px.pie(df_sorted.sort_values(by="stress_level"), names="Label", hole=0.42,
                   color_discrete_sequence=px.colors.qualitative.Bold,
                   title="Stress Level Distribution")
    donut.update_traces(textinfo="percent+label", textfont=dict(color="white", size=13))
    donut.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white")

    # ✅ Avg Stress vs Sleep Quality (red shades)
    avg_df = df.groupby("sleep_quality")["stress_level"].mean().reset_index()
    avg_chart = px.bar(
    avg_df, x="sleep_quality", y="stress_level", color="stress_level",
    color_continuous_scale=["#FFCDD2", "#EF9A9A", "#E57373", "#F44336", "#B71C1C"],
    title="Avg Stress vs Sleep Quality"
    )
    
    # ✅ Corrected bar width setting
    avg_chart.update_traces(width=0.5, marker=dict(line=dict(width=0)))
    avg_chart.update_layout(plot_bgcolor="#222", paper_bgcolor="#111", font_color="white")

    # Feature Correlation Map
    corr_matrix = df.corr()
    short_labels = [c[:10] for c in corr_matrix.columns]
    heatmap = px.imshow(corr_matrix, text_auto=".2f", color_continuous_scale="RdBu_r",
                        labels=dict(color="Correlation"), x=short_labels, y=short_labels,
                        title="Feature Correlation Map")
    heatmap.update_layout(plot_bgcolor="#222", paper_bgcolor="#111",
                          font=dict(color="white", size=10),
                          xaxis=dict(tickfont=dict(color="white")),
                          yaxis=dict(tickfont=dict(color="white")))

    # Smooth Stress Distribution
    x_vals = np.linspace(df["stress_level"].min(), df["stress_level"].max(), 100)
    kde = gaussian_kde(df["stress_level"])
    dist = go.Figure(go.Scatter(x=x_vals, y=kde(x_vals), mode='lines', fill='tozeroy',
                                line=dict(color="#00B8D4", width=3)))
    dist.update_layout(title="Overall Stress Distribution (Smooth)",
                       plot_bgcolor="#222", paper_bgcolor="#111", font_color="white")

    # ✅ Overall Stress Trend (Smooth) — softer teal-blue
    trend = go.Figure(go.Scatter(y=df["stress_level"], mode='lines',
                                 line=dict(color="#26C6DA", width=2.5), fill='tozeroy'))
    trend.update_layout(title="Overall Stress Trend (Smooth)",
                        plot_bgcolor="#222", paper_bgcolor="#111", font_color="white")

    return scatter, violin, donut, avg_chart, heatmap, dist, trend


# ----------------------------------
# 🔮 Predictor
# ----------------------------------
@app.callback(
    Output("prediction-output", "children"),
    Input("predict-btn", "n_clicks"),
    [State(f"slider-{c}", "value") for c in
     ["anxiety_level", "self_esteem", "sleep_quality", "depression", "academic_performance"]]
)
def predict_click(n, a, s, q, d, p):
    if not n:
        return ""
    input_dict = {"anxiety_level": a, "self_esteem": s, "sleep_quality": q,
                  "depression": d, "academic_performance": p}
    prediction = predict_stress(input_dict, df)
    return f"Predicted Stress Level: {prediction:.2f}"


# ----------------------------------
# 🚀 Run App
# ----------------------------------
if __name__ == "__main__":
    passed_port = int(sys.argv[1]) if len(sys.argv) > 1 else port
    print(f"✅ Dashboard running at http://127.0.0.1:{passed_port}")
    app.run(port=passed_port)
