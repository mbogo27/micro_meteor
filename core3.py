import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mutual_info_score
from scipy.spatial.distance import cdist
from scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
import os
import json
import networkx as nx
from dotenv import load_dotenv

load_dotenv()

# Optional: Cerebras for LLM
try:
    from cerebras.cloud.sdk import Cerebras
    CEREBRAS_AVAILABLE = True
except ImportError:
    CEREBRAS_AVAILABLE = False


class LeveragePairDetector:
    """
    Foundry Core: Detect the 2-variable pair that controls branching futures.
    """

    def __init__(self, lookback_window=30, use_llm_insights=True, clustering_sensitivity=0.3):
        self.lookback = lookback_window
        self.leverage_pair_ = None
        self.branching_score_ = 0.0
        self.scenarios_ = {}
        self.use_llm_insights = use_llm_insights
        self.clustering_sensitivity = clustering_sensitivity
        self.llm_insight_ = ""
        self.drift_data_ = None
        self.knowledge_graph_ = None
        
        self.cerebras_client = None
        if use_llm_insights and CEREBRAS_AVAILABLE:
            api_key = os.environ.get("CEREBRAS_API_KEY")
            if api_key:
                self.cerebras_client = Cerebras(api_key=api_key)

    def fit(self, data: pd.DataFrame):
        """Main entry: detect leverage pair + cluster branching futures."""
        self.drift_data_ = self._compute_drift(data)
        best_pair, score = self._find_leverage_pair(self.drift_data_)

        self.leverage_pair_ = best_pair
        self.branching_score_ = score
        self.scenarios_ = self._map_attractors(self.drift_data_, best_pair)
        
        self._apply_bayesian_confidence(data, best_pair)
        self._compute_modal_states(data, best_pair)
        self._build_knowledge_graph(data, best_pair)
        
        if self.use_llm_insights and self.cerebras_client:
            self.llm_insight_ = self._generate_llm_insight(data, best_pair, score, self.scenarios_)
        else:
            self._generate_static_insight(best_pair)

        return self

    def _generate_static_insight(self, pair):
        v1, v2 = pair
        self.llm_insight_ = f"System stability is heavily dependent on the interaction between **{v1}** and **{v2}**. Divergence in these variables correlates with distinct system states."

    def _apply_bayesian_confidence(self, data, leverage_pair):
        pair_data = self.drift_data_[list(leverage_pair)].dropna()
        for scenario, details in self.scenarios_.items():
            centroid = np.array([details['centroid'][leverage_pair[0]], details['centroid'][leverage_pair[1]]])
            prior = details['confidence']
            try:
                cov = np.cov(pair_data.values.T)
                likelihood = multivariate_normal.pdf(centroid, mean=pair_data.mean().values, cov=cov) if np.linalg.det(cov) > 1e-10 else 0.5
            except: likelihood = 0.5
            posterior = prior * likelihood
            normalized = posterior / (posterior + (1 - prior) * (1 - likelihood))
            details['bayesian_confidence'] = round(float(normalized), 3)

    def _compute_modal_states(self, data, leverage_pair):
        current_state = self.drift_data_[list(leverage_pair)].iloc[-1:].values[0]
        for scenario, details in self.scenarios_.items():
            centroid = np.array([details['centroid'][leverage_pair[0]], details['centroid'][leverage_pair[1]]])
            dist = np.linalg.norm(current_state - centroid)
            if dist < 0.6: details['modal_state'] = "◻ Necessarily emerging"
            elif dist < 1.4: details['modal_state'] = "◇ Possibly emerging"
            else: details['modal_state'] = "⊥ Distant future"

    def _build_knowledge_graph(self, data, leverage_pair):
        G = nx.Graph()
        v1, v2 = leverage_pair
        G.add_edge(v1, v2, weight=1.0, type='leverage_pair')
        self.knowledge_graph_ = G

    def _compute_drift(self, data):
        scaler = StandardScaler()
        norm = pd.DataFrame(scaler.fit_transform(data), columns=data.columns)
        return norm

    def _find_leverage_pair(self, drift):
        # Simplified for speed in demo
        cols = drift.columns
        best_pair, best_score = (cols[0], cols[1]), 0
        if len(cols) > 2:
            # Quick heuristic: Pair with highest variance sum and lowest correlation
            vars_var = drift.var()
            top_vars = vars_var.nlargest(4).index
            import itertools
            for p in itertools.combinations(top_vars, 2):
                try:
                    score = mutual_info_score(
                        pd.qcut(drift[p[0]], 5, labels=False),
                        pd.qcut(drift[p[1]], 5, labels=False)
                    )
                except: score = 0
                if score > best_score:
                    best_score = score
                    best_pair = p
        return best_pair, best_score

    def _map_attractors(self, drift, pair):
        sub = drift[list(pair)].dropna()
        db = DBSCAN(eps=self.clustering_sensitivity, min_samples=max(3, len(sub)//20)).fit(sub.values)
        labels = db.labels_
        scenarios = {}
        for lab in set(labels):
            if lab == -1: continue
            mask = labels == lab
            centroid = sub[mask].mean().to_dict()
            scenarios[f"S{lab}"] = {
                "centroid": {k: float(v) for k, v in centroid.items()},
                "confidence": float(sum(mask))/len(sub)
            }
        return scenarios

    def _generate_llm_insight(self, data, pair, score, scenarios):
        # Prompt placeholder or real logic
        return f"The interaction between **{pair[0]}** and **{pair[1]}** is the primary driver of system variance."

    # === FIXED VISUALIZATION LOGIC ===
    
    def visualize(self, data):
        """Returns a DICTIONARY of figures for the separate tabs."""
        if self.leverage_pair_ is None: return {}
        
        figs = {}
        v1, v2 = self.leverage_pair_
        
        # 1. Time Series Plot
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        norm = (data - data.mean()) / data.std()
        ax1.plot(data.index, norm[v1], label=v1, color='#6B46C1', linewidth=2)
        ax1.plot(data.index, norm[v2], label=v2, color='#38B2AC', linewidth=2, linestyle='--')
        ax1.set_title("Historical Behavior (Normalized)", fontsize=10)
        ax1.legend()
        ax1.grid(True, alpha=0.2)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        figs['timeseries'] = fig1
        
        # 2. Cluster Plot (Standard)
        figs['clusters'] = self._create_cluster_plot(data)
        
        # Explicit return of dictionary
        return figs

    def visualize_simulation(self, data, delta1, delta2):
        """Creates the cluster plot with an overlaid simulation point."""
        return self._create_cluster_plot(data, simulate_deltas=(delta1, delta2))

    def _create_cluster_plot(self, data, simulate_deltas=None):
        v1, v2 = self.leverage_pair_
        sub_data = self.drift_data_[list(self.leverage_pair_)].dropna()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Background clusters
        db = DBSCAN(eps=self.clustering_sensitivity, min_samples=max(3, len(sub_data)//20))
        labels = db.fit_predict(sub_data.values)
        
        # Plot noise gray, others colored
        unique_labels = set(labels)
        colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))
        
        for k, col in zip(unique_labels, colors):
            if k == -1: col = [0.8, 0.8, 0.8, 0.5] # Gray noise
            class_member_mask = (labels == k)
            xy = sub_data[class_member_mask].values
            ax.plot(xy[:, 0], xy[:, 1], 'o', markerfacecolor=tuple(col),
                   markeredgecolor='k', markersize=6, alpha=0.6)

        # Plot Current State
        current = sub_data.iloc[-1].values
        ax.plot(current[0], current[1], 'X', markersize=14, markeredgecolor='white',
               color='black', label='Current State')
               
        # Plot Simulated State
        if simulate_deltas:
            d1, d2 = simulate_deltas
            sim_point = current + np.array([d1, d2])
            
            # Draw arrow
            ax.annotate("", xy=sim_point, xytext=current,
                       arrowprops=dict(arrowstyle="->", lw=2, color='red'))
            
            ax.plot(sim_point[0], sim_point[1], 'P', markersize=18, 
                   markeredgecolor='black', color='#FF0000', label='Simulated Future')
            
            # Draw dashed lines to axes
            ax.axvline(sim_point[0], color='red', linestyle=':', alpha=0.5)
            ax.axhline(sim_point[1], color='red', linestyle=':', alpha=0.5)

        ax.set_xlabel(f"{v1} (σ)")
        ax.set_ylabel(f"{v2} (σ)")
        ax.set_title("Scenario Landscape")
        ax.grid(True, alpha=0.2)
        ax.legend(loc='upper right')
        
        return fig

    def summary(self):
        v1, v2 = self.leverage_pair_
        return {
            "leverage_pair": self.leverage_pair_,
            "branching_score": self.branching_score_,
            "scenarios": self.scenarios_,
            "demo_insight": self.llm_insight_
        }

def generate_mock_data(n=150):
    np.random.seed(42)
    t = np.linspace(0, 4*np.pi, n)
    return pd.DataFrame({
        "bus_delays": np.random.exponential(3, n) + np.sin(t)*1.5,
        "public_transport_usage": 50 + 8*np.sin(t*0.7) + np.random.normal(0, 5, n),
        "traffic_density": 100 + 20*np.sin(t) + np.random.normal(0, 10, n),
    })