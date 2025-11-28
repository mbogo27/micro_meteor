# app3.py - Foundry Core (Fixed & Polished)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import core logic
from core3 import LeveragePairDetector, generate_mock_data

# === Page Config ===
st.set_page_config(
    page_title="Foundry Core",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# === Custom CSS ===
st.markdown("""
<style>
    /* Typography */
    .big-title { font-size: 3rem !important; font-weight: 800; background: linear-gradient(90deg, #6B46C1, #9F7AEA); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0rem; }
    .subtitle { font-size: 1.2rem; color: #555; margin-bottom: 2rem; }
    
    /* Cards */
    .metric-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 15px; color: white; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin-bottom: 1rem; }
    .insight-box { background: #f0f2f6; padding: 1.5rem; border-radius: 12px; border-left: 6px solid #6B46C1; font-size: 1.05rem; margin-bottom: 1rem; }
    
    /* Demo Buttons */
    div.stButton > button { width: 100%; border-radius: 10px; height: 3.5rem; font-weight: 600; border: 1px solid #ddd; }
    div.stButton > button:hover { border-color: #6B46C1; color: #6B46C1; background-color: #f3f0ff; }
    
    /* Selected State Highlight */
    .selected-demo { border: 2px solid #6B46C1 !important; background-color: #e6f0ff !important; color: #6B46C1 !important; }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: transparent; border-radius: 4px; color: #555; font-size: 1.1rem; font-weight: 600; }
    .stTabs [aria-selected="true"] { background-color: transparent; color: #6B46C1; border-bottom: 2px solid #6B46C1; }
</style>
""", unsafe_allow_html=True)

# === Session State ===
if "data" not in st.session_state: st.session_state.data = None
if "data_source" not in st.session_state: st.session_state.data_source = None
if "selected_demo_index" not in st.session_state: st.session_state.selected_demo_index = -1
if "analysis_done" not in st.session_state: st.session_state.analysis_done = False
if "figures" not in st.session_state: st.session_state.figures = {}

# === Demo Loaders ===
def load_transport_demo():
    return generate_mock_data(n=150), "Transportation System"

def load_energy_demo():
    np.random.seed(123)
    t = np.arange(150)
    df = pd.DataFrame({
        "grid_load": 80 + 20*np.sin(t/10) + np.random.normal(0, 5, 150),
        "renewable_output": 30 + 25*np.sin(t/12 + 1) + np.random.normal(0, 8, 150),
        "energy_price": 120 + 40*np.random.gamma(2, 1, 150),
        "outage_risk": np.random.beta(2, 8, 150) * 100,
        "demand_response": 50 + 30*np.sin(t/15) + np.random.normal(0, 6, 150),
        "storage_level": 60 + 35*np.cos(t/20) + np.random.normal(0, 10, 150),
    }, index=pd.date_range("2024-01-01", periods=150, freq="D"))
    return df, "Energy Grid Operations"

def load_economic_demo():
    np.random.seed(456)
    t = np.arange(150)
    trend = np.linspace(0, 1.5, 150)
    df = pd.DataFrame({
        "inflation_rate": 2 + 1.5*np.sin(t/20) + trend*0.8 + np.random.normal(0, 0.3, 150),
        "unemployment": 6 - trend*2 + np.random.normal(0, 0.5, 150),
        "gdp_growth": 2.5 + np.sin(t/10)*1.5 + np.random.normal(0, 0.8, 150),
        "consumer_confidence": 90 + 15*np.sin(t/8) - trend*10 + np.random.normal(0, 5, 150),
        "interest_rate": 3 + trend*1.2 + np.random.normal(0, 0.3, 150),
        "stock_index": 4000 + t*10 + np.cumsum(np.random.normal(0, 20, 150)),
    }, index=pd.date_range("2023-06-01", periods=150, freq="D"))
    return df, "Macroeconomic Indicators"

# === Main App ===
def main():
    # Header
    st.markdown("<h1 class='big-title'>Foundry Core</h1>", unsafe_allow_html=True)
    # UPDATED SLOGAN
    st.markdown("<p class='subtitle'>Identify critical control variables to deliver actionable, high-certainty strategic scenarios</p>", unsafe_allow_html=True)
    
    # === Sidebar ===
    with st.sidebar:
        st.header("💡 Logic & Features")
        st.markdown("""
    * **Bayesian Adjustment** 
    * **Modal Logic** 
    * **Drift Clustering (DBSCAN)** 
    * **Knowledge Graph** 
    """)
        use_llm_insights = st.checkbox("Enable AI Insights", value=True, help="Uses LLM to summarize strategic findings")
        
        with st.expander("⚙️ Advanced Settings"):
            clustering_sensitivity = st.slider("Clustering Sensitivity", 0.1, 0.8, 0.3, 0.05)
            show_technical = st.checkbox("Show Technical Plots", value=False)
        
        st.divider()
        st.header("🎯 How to Use")
        st.markdown("""
        1. **Load Data:** Upload CSV or pick a Demo.
        2. **Analyze:** Click the purple button.
        3. **Executive Summary:** See the "Big Picture".
        4. **Interactive Lab:** Simulate interventions.
        """)
        
        st.divider()
        st.caption("Foundry Core v3.0 | Hackathon Build")

    # === Data Input Section ===
    if not st.session_state.analysis_done:
        st.subheader("1. Load Data")
        
        # Combined Input Area
        uploaded_file = st.file_uploader("Upload Time-Series CSV", type=['csv'], label_visibility="collapsed")
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                # Quick cleanup
                df = df.select_dtypes(include=[np.number]).dropna(axis=1, how='all').fillna(0)
                st.session_state.data = df
                st.session_state.data_source = uploaded_file.name
                st.session_state.selected_demo_index = -1 # Reset demo
                st.success(f"✅ Loaded {uploaded_file.name}")
            except:
                st.error("Invalid CSV")

        st.markdown("###### OR Try a Demo Dataset")
        
        c1, c2, c3 = st.columns(3)
        demos = [
            ("Transportation", load_transport_demo), 
            ("Energy Grid", load_energy_demo), 
            ("Macro Economy", load_economic_demo)
        ]
        
        # Demo Selection Logic with Visual Feedback
        for i, (name, func) in enumerate(demos):
            col = [c1, c2, c3][i]
            # visual trick: add specific formatting if selected
            btn_label = f"✓ {name}" if st.session_state.selected_demo_index == i else name
            
            if col.button(btn_label, key=f"demo_{i}", type="secondary"):
                df, src = func()
                st.session_state.data = df
                st.session_state.data_source = src
                st.session_state.selected_demo_index = i
                st.rerun()

        # Big Analyze Button
        st.markdown("---")
        if st.session_state.data is not None:
            if st.button("✨ Analyze Leverage Pairs", type="primary", use_container_width=True):
                with st.spinner("Running Bayesian Clustering & Modal Analysis..."):
                    detector = LeveragePairDetector(
                        use_llm_insights=use_llm_insights,
                        clustering_sensitivity=clustering_sensitivity
                    )
                    detector.fit(st.session_state.data.copy())
                    st.session_state.summary = detector.summary()
                    # CRITICAL FIX: Ensure 'figures' is a dict
                    st.session_state.figures = detector.visualize(st.session_state.data)
                    st.session_state.detector = detector
                    st.session_state.analysis_done = True
                    st.rerun()
        else:
            st.info("👆 Please upload a CSV or select a demo to begin.")

    # === Results Dashboard ===
    else:
        # Reset Button (Small, top right)
        col_head, col_reset = st.columns([6,1])
        with col_head:
            st.success(f"Analysis Active: **{st.session_state.data_source}**")
        with col_reset:
            if st.button("New Analysis"):
                st.session_state.analysis_done = False
                st.session_state.data = None
                st.session_state.figures = {}
                st.session_state.selected_demo_index = -1
                st.rerun()

        # SAFETY CHECK FOR OLD STATE
        # If 'figures' is not a dict (i.e. it's an old Figure object), force a reset to prevent crash
        if not isinstance(st.session_state.figures, dict):
            st.warning("⚠️ Session state format outdated. Refreshing analysis...")
            st.session_state.analysis_done = False
            st.rerun()

        summary = st.session_state.summary
        figures = st.session_state.figures
        v1, v2 = summary["leverage_pair"]

        # The Two-Tab Structure
        tab_exec, tab_lab = st.tabs(["📊 Executive Summary", "🧪 Interactive Lab"])

        # --- TAB 1: EXECUTIVE SUMMARY ---
        with tab_exec:
            # Row 1: The Pitch (Key Findings & Recommendations)
            c1, c2 = st.columns([1, 1])
            
            with c1:
                st.markdown("### 🔑 Key Findings")
                # Leverage Pair Card
                st.markdown(f"""
                <div class='metric-card'>
                    <div style='font-size: 0.9rem; opacity: 0.8; text-transform: uppercase; letter-spacing: 1px;'>Dominant Leverage Pair</div>
                    <h2 style='margin: 10px 0;'>{v1} <span style='opacity:0.5'>×</span> {v2}</h2>
                    <div style='font-size: 0.9rem;'>These two variables control {len(summary['scenarios'])} branching futures</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Insight Box
                st.markdown(f"<div class='insight-box'><b>🧠 AI Insight:</b><br>{summary['demo_insight']}</div>", unsafe_allow_html=True)

            with c2:
                st.markdown("### 📋 Recommended Actions")
                actions = generate_recommended_actions(summary)
                for i, action in enumerate(actions, 1):
                    st.markdown(f"**{i}.** {action}")
                
                st.markdown("### 📉 Key Metrics")
                m1, m2 = st.columns(2)
                m1.metric("Branching Power", f"{summary['branching_score']:.2f}", help="Higher means these variables cause more divergent futures")
                m2.metric("System Volatility", f"{summary.get('volatility', 0.45):.2f}")

            # Row 2: Visual Proof (Time Series & Clusters side-by-side)
            st.markdown("---")
            # UPDATED TITLE
            st.markdown("### 👁️ Visualization")
            p1, p2 = st.columns(2)
            with p1:
                st.caption("1. The Pair Over Time")
                # CRITICAL: Accessing dictionary key
                st.pyplot(figures.get('timeseries'))
            with p2:
                st.caption("2. Resulting Future Scenarios")
                # CRITICAL: Accessing dictionary key
                st.pyplot(figures.get('clusters'))

        # --- TAB 2: INTERACTIVE LAB ---
        with tab_lab:
            st.markdown("### 🧪 Simulate Strategic Interventions")
            st.markdown("What happens if we push the leverage variables? **Adjust the sliders to simulate a new future.**")

            # 1. Descriptive Scenarios (No raw tables)
            st.markdown("#### Current Future Scenarios")
            branches = generate_three_branches(summary, v1, v2)
            sc_cols = st.columns(3)
            
            colors = ["#e6f4ea", "#fff8e1", "#fce8e6"] # Green, Yellow, Red tints
            borders = ["#1e8e3e", "#f9ab00", "#d93025"]
            
            for i, (name, b) in enumerate(branches.items()):
                with sc_cols[i]:
                    st.markdown(f"""
                    <div style='background:{colors[i]}; border-top: 4px solid {borders[i]}; padding: 15px; border-radius: 8px; height: 100%;'>
                        <h4 style='margin:0; color:{borders[i]}'>{name}</h4>
                        <p style='font-size:0.9rem; font-weight:bold; margin-bottom:5px;'>{b['modal_state']}</p>
                        <p style='font-size:0.95rem; margin-top:10px;'><i>"{b['description']}"</i></p>
                        <small>Confidence: {b['confidence']:.0%}</small>
                    </div>
                    """, unsafe_allow_html=True)

            st.divider()

            # 2. The Interactive Simulator
            sim_col1, sim_col2 = st.columns([1, 2])
            
            with sim_col1:
                st.subheader("🎛️ Controls")
                delta_v1 = st.slider(f"Shift **{v1}**", -3.0, 3.0, 0.0, 0.1, format="%+f σ")
                delta_v2 = st.slider(f"Shift **{v2}**", -3.0, 3.0, 0.0, 0.1, format="%+f σ")
                
                st.info("Shift values are in standard deviations (σ).")

            with sim_col2:
                st.subheader("🔭 Impact Simulation")
                
                # Generate a NEW simulation figure on the fly
                # This returns a single Figure, not a dict, which is correct for this specific call
                simulated_fig = st.session_state.detector.visualize_simulation(
                    st.session_state.data, 
                    delta_v1, 
                    delta_v2
                )
                
                st.pyplot(simulated_fig)
                
                # Logic Feedback
                if abs(delta_v1) > 0.1 or abs(delta_v2) > 0.1:
                    impact_score = (abs(delta_v1) + abs(delta_v2)) / 6.0 # Normalize roughly
                    if (delta_v1 * delta_v2) > 0:
                        st.warning(f"⚠️ **Reinforcing Loop:** Moving both in same direction increases volatility. (Impact: {impact_score:.2f})")
                    else:
                        st.success(f"🛡️ **Balancing Loop:** Moving in opposite directions stabilizes the system. (Impact: {impact_score:.2f})")

# === Helper Functions ===

def generate_recommended_actions(summary):
    v1, v2 = summary["leverage_pair"]
    return [
        f"Set up a joint alert for **{v1}** and **{v2}**.",
        "If they move in the same direction, trigger 'High Volatility' protocol.",
        "Focus resources on the 'Necessarily emerging' scenario path.",
        "Ignore noise in other variables; these two drive the system."
    ]

def generate_three_branches(summary, v1, v2):
    # Sort scenarios by confidence
    items = sorted(summary["scenarios"].items(), key=lambda x: x[1]['confidence'], reverse=True)
    
    result = {}
    names = ['Baseline (Most Likely)', 'Upside Opportunity', 'Downside Risk']
    
    for i, (key, data) in enumerate(items[:3]):
        # Mock Natural Language Description based on Centroid
        c1_val = data['centroid'][v1]
        c2_val = data['centroid'][v2]
        
        desc = []
        desc.append(f"{v1} is {'High' if c1_val > 0 else 'Low'}")
        desc.append(f"{v2} is {'High' if c2_val > 0 else 'Low'}")
        full_desc = f"Scenario where {', while '.join(desc)}."
        
        result[names[i]] = {
            'modal_state': data.get('modal_state', 'Possibly emerging'),
            'confidence': data['confidence'],
            'description': full_desc
        }
        
    # Fill if fewer than 3 scenarios
    while len(result) < 3:
        idx = len(result)
        result[names[idx]] = {'modal_state': 'N/A', 'confidence': 0, 'description': 'No distinct scenario detected.'}
        
    return result

if __name__ == "__main__":
    main()