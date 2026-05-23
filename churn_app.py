# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import plotly.express as px
# import plotly.graph_objects as go
# from plotly.subplots import make_subplots

# # ─── Page Config ──────────────────────────────────────────────────────────────
# st.set_page_config(
#     page_title="ChurnGuard · Customer Retention Intelligence",
#     page_icon="🛡️",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# # ─── Custom CSS ───────────────────────────────────────────────────────────────
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

# :root {
#     --bg: #0d1117;
#     --surface: #161b22;
#     --surface2: #21262d;
#     --border: #30363d;
#     --accent: #3fb950;
#     --accent-dim: #1a4a24;
#     --danger: #f85149;
#     --danger-dim: #3d1a1a;
#     --warning: #d29922;
#     --warning-dim: #3d2e00;
#     --text-primary: #e6edf3;
#     --text-muted: #7d8590;
#     --text-subtle: #484f58;
# }

# html, body, [class*="css"] {
#     font-family: 'DM Sans', sans-serif;
#     color: var(--text-primary);
# }

# .stApp { background-color: var(--bg); }

# /* Sidebar */
# [data-testid="stSidebar"] {
#     background-color: var(--surface) !important;
#     border-right: 1px solid var(--border) !important;
# }
# [data-testid="stSidebar"] * { color: var(--text-primary) !important; }

# /* Inputs */
# .stSelectbox > div > div, .stSlider, .stNumberInput {
#     background-color: var(--surface2) !important;
#     border-radius: 8px;
# }

# /* Cards */
# .metric-card {
#     background: var(--surface);
#     border: 1px solid var(--border);
#     border-radius: 12px;
#     padding: 20px 24px;
#     margin-bottom: 12px;
# }
# .metric-card h3 { font-size: 13px; color: var(--text-muted); font-weight: 500; margin: 0 0 6px; letter-spacing: 0.08em; text-transform: uppercase; }
# .metric-card .value { font-size: 32px; font-weight: 700; line-height: 1; color: var(--text-primary); }
# .metric-card .delta { font-size: 13px; margin-top: 6px; color: var(--text-muted); }

# /* Risk badge */
# .risk-high { background: var(--danger-dim); border: 1px solid var(--danger); border-radius: 24px; padding: 6px 16px; color: var(--danger); font-weight: 600; font-size: 14px; display: inline-block; }
# .risk-low  { background: var(--accent-dim); border: 1px solid var(--accent); border-radius: 24px; padding: 6px 16px; color: var(--accent); font-weight: 600; font-size: 14px; display: inline-block; }

# /* Section headers */
# .section-label {
#     font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase;
#     color: var(--text-subtle); font-weight: 600; margin: 20px 0 12px;
#     padding-bottom: 8px; border-bottom: 1px solid var(--border);
# }

# /* Predict button */
# .stButton > button {
#     width: 100%; background: var(--accent) !important; color: #0d1117 !important;
#     font-family: 'DM Sans', sans-serif !important; font-weight: 700 !important;
#     font-size: 15px !important; border: none !important; border-radius: 10px !important;
#     padding: 14px !important; cursor: pointer; transition: opacity 0.2s;
# }
# .stButton > button:hover { opacity: 0.88 !important; }

# /* Tabs */
# [data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 10px; border: 1px solid var(--border); padding: 4px; gap: 4px; }
# [data-baseweb="tab"] { border-radius: 7px !important; color: var(--text-muted) !important; font-family: 'DM Sans', sans-serif !important; }
# [aria-selected="true"][data-baseweb="tab"] { background: var(--surface2) !important; color: var(--text-primary) !important; }

# /* Dividers */
# hr { border-color: var(--border) !important; }

# /* Probability bar */
# .prob-bar-wrap { background: var(--surface2); border-radius: 8px; height: 12px; overflow: hidden; margin: 8px 0; }
# .prob-bar-fill { height: 12px; border-radius: 8px; transition: width 0.5s ease; }

# /* Hide Streamlit branding */
# #MainMenu, footer, header { visibility: hidden; }

# /* Scrollbar */
# ::-webkit-scrollbar { width: 6px; }
# ::-webkit-scrollbar-track { background: var(--bg); }
# ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
# </style>
# """, unsafe_allow_html=True)


# # ─── Load Assets ──────────────────────────────────────────────────────────────
# @st.cache_resource
# def load_model():
#     return joblib.load("logistic.pkl")

# @st.cache_data
# def load_data():
#     df = pd.read_csv("customer_churn_prediction_dataset.csv")
#     return df

# model = load_model()
# df    = load_data()


# # ─── Helpers ──────────────────────────────────────────────────────────────────
# # Exact 45 features the model was trained on — in training order
# MODEL_FEATURES = [
#     "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
#     "gender_Female", "gender_Male",
#     "Partner_No", "Partner_Yes",
#     "Dependents_No", "Dependents_Yes",
#     "PhoneService_No", "PhoneService_Yes",
#     "MultipleLines_No", "MultipleLines_No phone service", "MultipleLines_Yes",
#     "InternetService_DSL", "InternetService_Fiber optic", "InternetService_No",
#     "OnlineSecurity_No", "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
#     "OnlineBackup_No", "OnlineBackup_No internet service", "OnlineBackup_Yes",
#     "DeviceProtection_No", "DeviceProtection_No internet service", "DeviceProtection_Yes",
#     "TechSupport_No", "TechSupport_No internet service", "TechSupport_Yes",
#     "StreamingTV_No", "StreamingTV_No internet service", "StreamingTV_Yes",
#     "StreamingMovies_No", "StreamingMovies_No internet service", "StreamingMovies_Yes",
#     "Contract_Month-to-month", "Contract_One year", "Contract_Two year",
#     "PaperlessBilling_No", "PaperlessBilling_Yes",
#     "PaymentMethod_Bank transfer", "PaymentMethod_Credit card",
#     "PaymentMethod_Electronic check", "PaymentMethod_Mailed check",
# ]

# # Categorical columns and their allowed values (for one-hot encoding)
# CAT_COLS = {
#     "gender":            ["Female", "Male"],
#     "Partner":           ["No", "Yes"],
#     "Dependents":        ["No", "Yes"],
#     "PhoneService":      ["No", "Yes"],
#     "MultipleLines":     ["No", "No phone service", "Yes"],
#     "InternetService":   ["DSL", "Fiber optic", "No"],
#     "OnlineSecurity":    ["No", "No internet service", "Yes"],
#     "OnlineBackup":      ["No", "No internet service", "Yes"],
#     "DeviceProtection":  ["No", "No internet service", "Yes"],
#     "TechSupport":       ["No", "No internet service", "Yes"],
#     "StreamingTV":       ["No", "No internet service", "Yes"],
#     "StreamingMovies":   ["No", "No internet service", "Yes"],
#     "Contract":          ["Month-to-month", "One year", "Two year"],
#     "PaperlessBilling":  ["No", "Yes"],
#     "PaymentMethod":     ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
# }

# def build_input_df(inputs: dict) -> pd.DataFrame:
#     # Start with all 45 features zeroed out
#     row = {feat: 0 for feat in MODEL_FEATURES}

#     # Numeric features — set directly
#     row["SeniorCitizen"]  = int(inputs["SeniorCitizen"])
#     row["tenure"]         = float(inputs["tenure"])
#     row["MonthlyCharges"] = float(inputs["MonthlyCharges"])
#     row["TotalCharges"]   = float(inputs["TotalCharges"])

#     # One-hot encode every categorical column
#     for col, options in CAT_COLS.items():
#         selected = inputs[col]
#         for opt in options:
#             key = f"{col}_{opt}"
#             row[key] = 1 if selected == opt else 0

#     # Return as DataFrame with columns in exact model order
#     return pd.DataFrame([row])[MODEL_FEATURES]


# def churn_probability(inputs: dict):
#     X    = build_input_df(inputs)
#     prob = model.predict_proba(X)[0]
#     return float(prob[1])          # P(Churn=Yes)


# def plot_gauge(prob: float):
#     color = "#f85149" if prob > 0.5 else "#3fb950"
#     fig = go.Figure(go.Indicator(
#         mode="gauge+number",
#         value=prob * 100,
#         number={"suffix": "%", "font": {"size": 40, "color": "#e6edf3", "family": "DM Sans"}},
#         gauge={
#             "axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "#30363d",
#                      "tickfont": {"color": "#7d8590", "size": 11}},
#             "bar":  {"color": color, "thickness": 0.28},
#             "bgcolor": "#21262d",
#             "borderwidth": 0,
#             "steps": [
#                 {"range": [0,  40],  "color": "#1a4a24"},
#                 {"range": [40, 60],  "color": "#3d2e00"},
#                 {"range": [60, 100], "color": "#3d1a1a"},
#             ],
#             "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.8, "value": prob * 100},
#         },
#     ))
#     fig.update_layout(
#         height=220, margin=dict(l=24, r=24, t=16, b=0),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
#         font={"family": "DM Sans"},
#     )
#     return fig


# def plot_churn_dist():
#     counts = df["Churn"].value_counts().reset_index()
#     counts.columns = ["Status", "Count"]
#     counts["Color"] = counts["Status"].map({"Yes": "#f85149", "No": "#3fb950"})
#     fig = go.Figure(go.Bar(
#         x=counts["Status"], y=counts["Count"],
#         marker_color=counts["Color"],
#         text=counts["Count"], textposition="outside",
#         textfont={"color": "#e6edf3", "family": "DM Sans", "size": 13},
#     ))
#     fig.update_layout(
#         height=280, margin=dict(l=0, r=0, t=8, b=0),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
#         xaxis=dict(showgrid=False, color="#7d8590"),
#         yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590"),
#         showlegend=False, font={"family": "DM Sans"},
#     )
#     return fig


# def plot_monthly_charges():
#     fig = go.Figure()
#     for status, color in [("Yes", "#f85149"), ("No", "#3fb950")]:
#         vals = df[df["Churn"] == status]["MonthlyCharges"]
#         fig.add_trace(go.Violin(
#             x=[status] * len(vals), y=vals, name=status,
#             fillcolor=color, opacity=0.7,
#             line_color=color, box_visible=True, meanline_visible=True,
#         ))
#     fig.update_layout(
#         height=280, margin=dict(l=0, r=0, t=8, b=0),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
#         xaxis=dict(showgrid=False, color="#7d8590"),
#         yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590", title="Monthly Charges ($)"),
#         showlegend=False, violingap=0.3, font={"family": "DM Sans"},
#     )
#     return fig


# def plot_contract_churn():
#     ct = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
#     fig = px.bar(
#         ct, x="Contract", y="Count", color="Churn", barmode="group",
#         color_discrete_map={"Yes": "#f85149", "No": "#3fb950"},
#     )
#     fig.update_layout(
#         height=280, margin=dict(l=0, r=0, t=8, b=0),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
#         xaxis=dict(showgrid=False, color="#7d8590"),
#         yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590"),
#         legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7d8590")),
#         font={"family": "DM Sans"},
#     )
#     return fig


# def plot_tenure_scatter():
#     sample = df.sample(min(200, len(df)), random_state=42)
#     fig = px.scatter(
#         sample, x="tenure", y="MonthlyCharges", color="Churn",
#         color_discrete_map={"Yes": "#f85149", "No": "#3fb950"},
#         opacity=0.7, size_max=8,
#     )
#     fig.update_layout(
#         height=280, margin=dict(l=0, r=0, t=8, b=0),
#         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
#         xaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590", title="Tenure (months)"),
#         yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590", title="Monthly Charges ($)"),
#         legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7d8590")),
#         font={"family": "DM Sans"},
#     )
#     return fig


# # ─── Sidebar — Customer Inputs ─────────────────────────────────────────────────
# with st.sidebar:
#     st.markdown("## 🛡️ ChurnGuard")
#     st.markdown("<div style='color:#7d8590;font-size:13px;margin-bottom:20px'>Customer Retention Intelligence</div>", unsafe_allow_html=True)

#     st.markdown("<div class='section-label'>Demographics</div>", unsafe_allow_html=True)
#     gender        = st.selectbox("Gender", ["Male", "Female"])
#     senior        = st.selectbox("Senior Citizen", ["No", "Yes"])
#     partner       = st.selectbox("Has Partner", ["Yes", "No"])
#     dependents    = st.selectbox("Has Dependents", ["Yes", "No"])

#     st.markdown("<div class='section-label'>Account Info</div>", unsafe_allow_html=True)
#     tenure        = st.slider("Tenure (months)", 0, 72, 12)
#     contract      = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
#     payment       = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
#     paperless     = st.selectbox("Paperless Billing", ["Yes", "No"])

#     st.markdown("<div class='section-label'>Charges</div>", unsafe_allow_html=True)
#     monthly       = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.5)
#     total         = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly), step=10.0)

#     st.markdown("<div class='section-label'>Services</div>", unsafe_allow_html=True)
#     phone         = st.selectbox("Phone Service", ["Yes", "No"])
#     multilines    = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"])
#     internet      = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
#     online_sec    = st.selectbox("Online Security", ["No", "No internet service", "Yes"])
#     online_bkp    = st.selectbox("Online Backup", ["No", "No internet service", "Yes"])
#     device_prot   = st.selectbox("Device Protection", ["No", "No internet service", "Yes"])
#     tech_supp     = st.selectbox("Tech Support", ["No", "No internet service", "Yes"])
#     streaming_tv  = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
#     streaming_mov = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"])

#     st.markdown("<br>", unsafe_allow_html=True)
#     predict_btn = st.button("⚡ Run Prediction")

# # ─── Assemble inputs ──────────────────────────────────────────────────────────
# inputs = dict(
#     gender=gender, SeniorCitizen=1 if senior == "Yes" else 0,
#     Partner=partner, Dependents=dependents, tenure=tenure,
#     PhoneService=phone, MultipleLines=multilines, InternetService=internet,
#     OnlineSecurity=online_sec, OnlineBackup=online_bkp,
#     DeviceProtection=device_prot, TechSupport=tech_supp,
#     StreamingTV=streaming_tv, StreamingMovies=streaming_mov,
#     Contract=contract, PaperlessBilling=paperless,
#     PaymentMethod=payment, MonthlyCharges=monthly, TotalCharges=total,
# )

# # ─── Main Panel ───────────────────────────────────────────────────────────────
# st.markdown("# Customer Churn Intelligence")
# st.markdown("<div style='color:#7d8590;font-size:14px;margin-bottom:24px'>Predict churn risk · Explore retention patterns · Act before it's too late</div>", unsafe_allow_html=True)

# tab1, tab2 = st.tabs(["  🎯  Prediction  ", "  📊  Analytics  "])

# # ── TAB 1 — Prediction ─────────────────────────────────────────────────────
# with tab1:
#     prob = churn_probability(inputs)

#     kpi1, kpi2, kpi3 = st.columns(3)

#     churn_rate = (df["Churn"] == "Yes").mean()
#     avg_monthly = df["MonthlyCharges"].mean()

#     with kpi1:
#         st.markdown(f"""
#         <div class='metric-card'>
#             <h3>Dataset Size</h3>
#             <div class='value'>{len(df):,}</div>
#             <div class='delta'>300 customers loaded</div>
#         </div>""", unsafe_allow_html=True)

#     with kpi2:
#         st.markdown(f"""
#         <div class='metric-card'>
#             <h3>Avg Monthly Charge</h3>
#             <div class='value'>${avg_monthly:.0f}</div>
#             <div class='delta'>across all customers</div>
#         </div>""", unsafe_allow_html=True)

#     with kpi3:
#         st.markdown(f"""
#         <div class='metric-card'>
#             <h3>Overall Churn Rate</h3>
#             <div class='value'>{churn_rate:.0%}</div>
#             <div class='delta'>{int(churn_rate * len(df))} churned customers</div>
#         </div>""", unsafe_allow_html=True)

#     st.markdown("<hr>", unsafe_allow_html=True)

#     col_gauge, col_result = st.columns([1, 1], gap="large")

#     with col_gauge:
#         st.markdown("#### Churn Risk Gauge")
#         st.plotly_chart(plot_gauge(prob), use_container_width=True, config={"displayModeBar": False})

#     with col_result:
#         st.markdown("#### Risk Assessment")
#         st.markdown("<br>", unsafe_allow_html=True)

#         if prob > 0.5:
#             badge = f"<span class='risk-high'>🔴 High Risk — {prob:.1%}</span>"
#             verdict = "This customer is **likely to churn**. Immediate retention action recommended."
#         else:
#             badge = f"<span class='risk-low'>🟢 Low Risk — {prob:.1%}</span>"
#             verdict = "This customer is **likely to stay**. Continue standard engagement."

#         st.markdown(badge, unsafe_allow_html=True)
#         st.markdown("<br>", unsafe_allow_html=True)
#         st.markdown(verdict)

#         # Probability bar
#         bar_color = "#f85149" if prob > 0.5 else "#3fb950"
#         st.markdown(f"""
#         <div style='margin-top:16px'>
#             <div style='display:flex;justify-content:space-between;font-size:12px;color:#7d8590;margin-bottom:4px'>
#                 <span>Stay</span><span>Churn</span>
#             </div>
#             <div class='prob-bar-wrap'>
#                 <div class='prob-bar-fill' style='width:{prob*100:.1f}%;background:{bar_color}'></div>
#             </div>
#             <div style='font-family:"DM Mono",monospace;font-size:12px;color:#7d8590;margin-top:4px'>
#                 P(Churn) = {prob:.4f} &nbsp;|&nbsp; P(Stay) = {1-prob:.4f}
#             </div>
#         </div>""", unsafe_allow_html=True)

#         st.markdown("<br>", unsafe_allow_html=True)

#         # Top risk factors
#         st.markdown("**Key Factors in This Profile**")
#         factors = []
#         if contract == "Month-to-month":
#             factors.append("⚠️ Month-to-month contract (high risk)")
#         if internet == "Fiber optic":
#             factors.append("⚠️ Fiber optic internet (correlated with churn)")
#         if payment == "Electronic check":
#             factors.append("⚠️ Electronic check payment")
#         if paperless == "Yes":
#             factors.append("⚠️ Paperless billing enabled")
#         if tenure < 12:
#             factors.append("⚠️ Low tenure (< 12 months)")
#         if not factors:
#             factors = ["✅ No major risk flags identified"]
#         for f in factors[:4]:
#             st.markdown(f"- {f}")

#     if predict_btn:
#         st.success(f"✅ Prediction updated — Churn probability: **{prob:.1%}**")


# # ── TAB 2 — Analytics ──────────────────────────────────────────────────────
# with tab2:
#     st.markdown("#### Dataset Analytics")
#     st.markdown("<div style='color:#7d8590;font-size:13px;margin-bottom:20px'>Explore patterns from the 300-customer training set</div>", unsafe_allow_html=True)

#     row1a, row1b = st.columns(2, gap="large")

#     with row1a:
#         st.markdown("**Churn Distribution**")
#         st.plotly_chart(plot_churn_dist(), use_container_width=True, config={"displayModeBar": False})

#     with row1b:
#         st.markdown("**Monthly Charges by Churn Status**")
#         st.plotly_chart(plot_monthly_charges(), use_container_width=True, config={"displayModeBar": False})

#     row2a, row2b = st.columns(2, gap="large")

#     with row2a:
#         st.markdown("**Contract Type vs Churn**")
#         st.plotly_chart(plot_contract_churn(), use_container_width=True, config={"displayModeBar": False})

#     with row2b:
#         st.markdown("**Tenure vs Monthly Charges**")
#         st.plotly_chart(plot_tenure_scatter(), use_container_width=True, config={"displayModeBar": False})

#     st.markdown("<hr>", unsafe_allow_html=True)
#     st.markdown("**Raw Data Preview**")
#     st.dataframe(
#         df.head(20).style.applymap(
#             lambda v: "color: #f85149" if v == "Yes" else ("color: #3fb950" if v == "No" else ""),
#             subset=["Churn"]
#         ),
#         use_container_width=True,
#         height=340,
#     )
#--------------------------------------------------------------------------------------------------------




import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ChurnGuard · Customer Retention Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

:root {
    --bg: #0d1117;
    --surface: #161b22;
    --surface2: #21262d;
    --border: #30363d;
    --accent: #3fb950;
    --accent-dim: #1a4a24;
    --danger: #f85149;
    --danger-dim: #3d1a1a;
    --warning: #d29922;
    --warning-dim: #3d2e00;
    --text-primary: #e6edf3;
    --text-muted: #7d8590;
    --text-subtle: #484f58;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text-primary);
}

.stApp { background-color: var(--bg); }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* Inputs */
.stSelectbox > div > div, .stSlider, .stNumberInput {
    background-color: var(--surface2) !important;
    border-radius: 8px;
}

/* Cards */
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
}
.metric-card h3 { font-size: 13px; color: var(--text-muted); font-weight: 500; margin: 0 0 6px; letter-spacing: 0.08em; text-transform: uppercase; }
.metric-card .value { font-size: 32px; font-weight: 700; line-height: 1; color: var(--text-primary); }
.metric-card .delta { font-size: 13px; margin-top: 6px; color: var(--text-muted); }

/* Risk badge */
.risk-high { background: var(--danger-dim); border: 1px solid var(--danger); border-radius: 24px; padding: 6px 16px; color: var(--danger); font-weight: 600; font-size: 14px; display: inline-block; }
.risk-low  { background: var(--accent-dim); border: 1px solid var(--accent); border-radius: 24px; padding: 6px 16px; color: var(--accent); font-weight: 600; font-size: 14px; display: inline-block; }

/* Section headers */
.section-label {
    font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase;
    color: var(--text-subtle); font-weight: 600; margin: 20px 0 12px;
    padding-bottom: 8px; border-bottom: 1px solid var(--border);
}

/* Predict button */
.stButton > button {
    width: 100%; background: var(--accent) !important; color: #0d1117 !important;
    font-family: 'DM Sans', sans-serif !important; font-weight: 700 !important;
    font-size: 15px !important; border: none !important; border-radius: 10px !important;
    padding: 14px !important; cursor: pointer; transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* Tabs */
[data-baseweb="tab-list"] { background: var(--surface) !important; border-radius: 10px; border: 1px solid var(--border); padding: 4px; gap: 4px; }
[data-baseweb="tab"] { border-radius: 7px !important; color: var(--text-muted) !important; font-family: 'DM Sans', sans-serif !important; }
[aria-selected="true"][data-baseweb="tab"] { background: var(--surface2) !important; color: var(--text-primary) !important; }

/* Dividers */
hr { border-color: var(--border) !important; }

/* Probability bar */
.prob-bar-wrap { background: var(--surface2); border-radius: 8px; height: 12px; overflow: hidden; margin: 8px 0; }
.prob-bar-fill { height: 12px; border-radius: 8px; transition: width 0.5s ease; }

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ─── Load Assets ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("logistic.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("customer_churn_prediction_dataset.csv")
    return df

model = load_model()
df    = load_data()


# ─── Helpers ──────────────────────────────────────────────────────────────────
# Exact 45 features the model was trained on — in training order
MODEL_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "gender_Female", "gender_Male",
    "Partner_No", "Partner_Yes",
    "Dependents_No", "Dependents_Yes",
    "PhoneService_No", "PhoneService_Yes",
    "MultipleLines_No", "MultipleLines_No phone service", "MultipleLines_Yes",
    "InternetService_DSL", "InternetService_Fiber optic", "InternetService_No",
    "OnlineSecurity_No", "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
    "OnlineBackup_No", "OnlineBackup_No internet service", "OnlineBackup_Yes",
    "DeviceProtection_No", "DeviceProtection_No internet service", "DeviceProtection_Yes",
    "TechSupport_No", "TechSupport_No internet service", "TechSupport_Yes",
    "StreamingTV_No", "StreamingTV_No internet service", "StreamingTV_Yes",
    "StreamingMovies_No", "StreamingMovies_No internet service", "StreamingMovies_Yes",
    "Contract_Month-to-month", "Contract_One year", "Contract_Two year",
    "PaperlessBilling_No", "PaperlessBilling_Yes",
    "PaymentMethod_Bank transfer", "PaymentMethod_Credit card",
    "PaymentMethod_Electronic check", "PaymentMethod_Mailed check",
]

# Categorical columns and their allowed values (for one-hot encoding)
CAT_COLS = {
    "gender":            ["Female", "Male"],
    "Partner":           ["No", "Yes"],
    "Dependents":        ["No", "Yes"],
    "PhoneService":      ["No", "Yes"],
    "MultipleLines":     ["No", "No phone service", "Yes"],
    "InternetService":   ["DSL", "Fiber optic", "No"],
    "OnlineSecurity":    ["No", "No internet service", "Yes"],
    "OnlineBackup":      ["No", "No internet service", "Yes"],
    "DeviceProtection":  ["No", "No internet service", "Yes"],
    "TechSupport":       ["No", "No internet service", "Yes"],
    "StreamingTV":       ["No", "No internet service", "Yes"],
    "StreamingMovies":   ["No", "No internet service", "Yes"],
    "Contract":          ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling":  ["No", "Yes"],
    "PaymentMethod":     ["Bank transfer", "Credit card", "Electronic check", "Mailed check"],
}

def build_input_df(inputs: dict) -> pd.DataFrame:
    # Start with all 45 features zeroed out
    row = {feat: 0 for feat in MODEL_FEATURES}

    # Numeric features — set directly
    row["SeniorCitizen"]  = int(inputs["SeniorCitizen"])
    row["tenure"]         = float(inputs["tenure"])
    row["MonthlyCharges"] = float(inputs["MonthlyCharges"])
    row["TotalCharges"]   = float(inputs["TotalCharges"])

    # One-hot encode every categorical column
    for col, options in CAT_COLS.items():
        selected = inputs[col]
        for opt in options:
            key = f"{col}_{opt}"
            row[key] = 1 if selected == opt else 0

    # Return as DataFrame with columns in exact model order
    return pd.DataFrame([row])[MODEL_FEATURES]


def churn_probability(inputs: dict):
    X    = build_input_df(inputs)
    prob = model.predict_proba(X)[0]
    return float(prob[1])          # P(Churn=Yes)


def plot_gauge(prob: float):
    color = "#f85149" if prob > 0.5 else "#3fb950"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 40, "color": "#e6edf3", "family": "DM Sans"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0, "tickcolor": "#30363d",
                     "tickfont": {"color": "#7d8590", "size": 11}},
            "bar":  {"color": color, "thickness": 0.28},
            "bgcolor": "#21262d",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  40],  "color": "#1a4a24"},
                {"range": [40, 60],  "color": "#3d2e00"},
                {"range": [60, 100], "color": "#3d1a1a"},
            ],
            "threshold": {"line": {"color": color, "width": 3}, "thickness": 0.8, "value": prob * 100},
        },
    ))
    fig.update_layout(
        height=220, margin=dict(l=24, r=24, t=16, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans"},
    )
    return fig


def plot_churn_dist():
    counts = df["Churn"].value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    counts["Color"] = counts["Status"].map({"Yes": "#f85149", "No": "#3fb950"})
    fig = go.Figure(go.Bar(
        x=counts["Status"], y=counts["Count"],
        marker_color=counts["Color"],
        text=counts["Count"], textposition="outside",
        textfont={"color": "#e6edf3", "family": "DM Sans", "size": 13},
    ))
    fig.update_layout(
        height=280, margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#7d8590"),
        yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590"),
        showlegend=False, font={"family": "DM Sans"},
    )
    return fig


def plot_monthly_charges():
    fig = go.Figure()
    for status, color in [("Yes", "#f85149"), ("No", "#3fb950")]:
        vals = df[df["Churn"] == status]["MonthlyCharges"]
        fig.add_trace(go.Violin(
            x=[status] * len(vals), y=vals, name=status,
            fillcolor=color, opacity=0.7,
            line_color=color, box_visible=True, meanline_visible=True,
        ))
    fig.update_layout(
        height=280, margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#7d8590"),
        yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590", title="Monthly Charges ($)"),
        showlegend=False, violingap=0.3, font={"family": "DM Sans"},
    )
    return fig


def plot_contract_churn():
    ct = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
    fig = px.bar(
        ct, x="Contract", y="Count", color="Churn", barmode="group",
        color_discrete_map={"Yes": "#f85149", "No": "#3fb950"},
    )
    fig.update_layout(
        height=280, margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#7d8590"),
        yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7d8590")),
        font={"family": "DM Sans"},
    )
    return fig


def plot_tenure_scatter():
    sample = df.sample(min(200, len(df)), random_state=42)
    fig = px.scatter(
        sample, x="tenure", y="MonthlyCharges", color="Churn",
        color_discrete_map={"Yes": "#f85149", "No": "#3fb950"},
        opacity=0.7, size_max=8,
    )
    fig.update_layout(
        height=280, margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590", title="Tenure (months)"),
        yaxis=dict(showgrid=True, gridcolor="#21262d", color="#7d8590", title="Monthly Charges ($)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#7d8590")),
        font={"family": "DM Sans"},
    )
    return fig


# ─── Sidebar — Customer Inputs ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ ChurnGuard")
    st.markdown("<div style='color:#7d8590;font-size:13px;margin-bottom:20px'>Customer Retention Intelligence</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-label'>Demographics</div>", unsafe_allow_html=True)
    gender        = st.selectbox("Gender", ["Male", "Female"])
    senior        = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner       = st.selectbox("Has Partner", ["Yes", "No"])
    dependents    = st.selectbox("Has Dependents", ["Yes", "No"])

    st.markdown("<div class='section-label'>Account Info</div>", unsafe_allow_html=True)
    tenure        = st.slider("Tenure (months)", 0, 72, 12)
    contract      = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    payment       = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
    paperless     = st.selectbox("Paperless Billing", ["Yes", "No"])

    st.markdown("<div class='section-label'>Charges</div>", unsafe_allow_html=True)
    monthly       = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, step=0.5)
    total         = st.number_input("Total Charges ($)", 0.0, 10000.0, float(tenure * monthly), step=10.0)

    st.markdown("<div class='section-label'>Services</div>", unsafe_allow_html=True)
    phone         = st.selectbox("Phone Service", ["Yes", "No"])
    multilines    = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"])
    internet      = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    online_sec    = st.selectbox("Online Security", ["No", "No internet service", "Yes"])
    online_bkp    = st.selectbox("Online Backup", ["No", "No internet service", "Yes"])
    device_prot   = st.selectbox("Device Protection", ["No", "No internet service", "Yes"])
    tech_supp     = st.selectbox("Tech Support", ["No", "No internet service", "Yes"])
    streaming_tv  = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
    streaming_mov = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"])

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Run Prediction")

# ─── Assemble inputs ──────────────────────────────────────────────────────────
inputs = dict(
    gender=gender, SeniorCitizen=1 if senior == "Yes" else 0,
    Partner=partner, Dependents=dependents, tenure=tenure,
    PhoneService=phone, MultipleLines=multilines, InternetService=internet,
    OnlineSecurity=online_sec, OnlineBackup=online_bkp,
    DeviceProtection=device_prot, TechSupport=tech_supp,
    StreamingTV=streaming_tv, StreamingMovies=streaming_mov,
    Contract=contract, PaperlessBilling=paperless,
    PaymentMethod=payment, MonthlyCharges=monthly, TotalCharges=total,
)

# ─── Main Panel ───────────────────────────────────────────────────────────────
st.markdown("# Customer Churn Intelligence")
st.markdown("<div style='color:#7d8590;font-size:14px;margin-bottom:24px'>Predict churn risk · Explore retention patterns · Act before it's too late</div>", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["  🎯  Prediction  ", "  📊  Analytics  "])

# ── TAB 1 — Prediction ─────────────────────────────────────────────────────
with tab1:
    prob = churn_probability(inputs)

    kpi1, kpi2, kpi3 = st.columns(3)

    churn_rate = (df["Churn"] == "Yes").mean()
    avg_monthly = df["MonthlyCharges"].mean()

    with kpi1:
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Dataset Size</h3>
            <div class='value'>{len(df):,}</div>
            <div class='delta'>300 customers loaded</div>
        </div>""", unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Avg Monthly Charge</h3>
            <div class='value'>${avg_monthly:.0f}</div>
            <div class='delta'>across all customers</div>
        </div>""", unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class='metric-card'>
            <h3>Overall Churn Rate</h3>
            <div class='value'>{churn_rate:.0%}</div>
            <div class='delta'>{int(churn_rate * len(df))} churned customers</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    col_gauge, col_result = st.columns([1, 1], gap="large")

    with col_gauge:
        st.markdown("#### Churn Risk Gauge")
        st.plotly_chart(plot_gauge(prob), use_container_width=True, config={"displayModeBar": False})

    with col_result:
        st.markdown("#### Risk Assessment")
        st.markdown("<br>", unsafe_allow_html=True)

        if prob > 0.5:
            badge = f"<span class='risk-high'>🔴 High Risk — {prob:.1%}</span>"
            verdict = "This customer is **likely to churn**. Immediate retention action recommended."
        else:
            badge = f"<span class='risk-low'>🟢 Low Risk — {prob:.1%}</span>"
            verdict = "This customer is **likely to stay**. Continue standard engagement."

        st.markdown(badge, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(verdict)

        # Probability bar
        bar_color = "#f85149" if prob > 0.5 else "#3fb950"
        st.markdown(f"""
        <div style='margin-top:16px'>
            <div style='display:flex;justify-content:space-between;font-size:12px;color:#7d8590;margin-bottom:4px'>
                <span>Stay</span><span>Churn</span>
            </div>
            <div class='prob-bar-wrap'>
                <div class='prob-bar-fill' style='width:{prob*100:.1f}%;background:{bar_color}'></div>
            </div>
            <div style='font-family:"DM Mono",monospace;font-size:12px;color:#7d8590;margin-top:4px'>
                P(Churn) = {prob:.4f} &nbsp;|&nbsp; P(Stay) = {1-prob:.4f}
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Top risk factors
        st.markdown("**Key Factors in This Profile**")
        factors = []
        if contract == "Month-to-month":
            factors.append("⚠️ Month-to-month contract (high risk)")
        if internet == "Fiber optic":
            factors.append("⚠️ Fiber optic internet (correlated with churn)")
        if payment == "Electronic check":
            factors.append("⚠️ Electronic check payment")
        if paperless == "Yes":
            factors.append("⚠️ Paperless billing enabled")
        if tenure < 12:
            factors.append("⚠️ Low tenure (< 12 months)")
        if not factors:
            factors = ["✅ No major risk flags identified"]
        for f in factors[:4]:
            st.markdown(f"- {f}")

    if predict_btn:
        st.success(f"✅ Prediction updated — Churn probability: **{prob:.1%}**")


# ── TAB 2 — Analytics ──────────────────────────────────────────────────────
with tab2:
    st.markdown("#### Dataset Analytics")
    st.markdown("<div style='color:#7d8590;font-size:13px;margin-bottom:20px'>Explore patterns from the 300-customer training set</div>", unsafe_allow_html=True)

    row1a, row1b = st.columns(2, gap="large")

    with row1a:
        st.markdown("**Churn Distribution**")
        st.plotly_chart(plot_churn_dist(), use_container_width=True, config={"displayModeBar": False})

    with row1b:
        st.markdown("**Monthly Charges by Churn Status**")
        st.plotly_chart(plot_monthly_charges(), use_container_width=True, config={"displayModeBar": False})

    row2a, row2b = st.columns(2, gap="large")

    with row2a:
        st.markdown("**Contract Type vs Churn**")
        st.plotly_chart(plot_contract_churn(), use_container_width=True, config={"displayModeBar": False})

    with row2b:
        st.markdown("**Tenure vs Monthly Charges**")
        st.plotly_chart(plot_tenure_scatter(), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("**Raw Data Preview**")
    st.dataframe(
        df.head(20).style.applymap(
            lambda v: "color: #f85149" if v == "Yes" else ("color: #3fb950" if v == "No" else ""),
            subset=["Churn"]
        ),
        use_container_width=True,
        height=340,
    )