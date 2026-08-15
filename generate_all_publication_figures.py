import os
import json
import math
import time
import zipfile
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from selenium import webdriver
from selenium.webdriver.edge.options import Options as EdgeOptions
from PIL import Image, ImageEnhance

# Set global matplotlib configuration for publication quality (IEEE / Nature standard)
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['text.antialiased'] = True
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

PUB_DIR = "Publication_Quality_Figures"
os.makedirs(PUB_DIR, exist_ok=True)

def save_fig_all_formats(fig, base_filename, dpi=600):
    """
    Helper function to export a matplotlib figure into 600 DPI PNG, Vector SVG, and Vector PDF.
    """
    png_path = os.path.join(PUB_DIR, f"{base_filename}.png")
    svg_path = os.path.join(PUB_DIR, f"{base_filename}.svg")
    pdf_path = os.path.join(PUB_DIR, f"{base_filename}.pdf")

    fig.savefig(png_path, dpi=dpi, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    fig.savefig(svg_path, format='svg', bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')

    print(f"  [SAVED] {base_filename} -> PNG (600 DPI), SVG, PDF")

# ==============================================================================
# 1. PPI NETWORKS
# ==============================================================================

def push_apart_nodes(pos, min_dist=0.22, iterations=400):
    pos_new = {node: np.array(coord, dtype=float) for node, coord in pos.items()}
    nodes = list(pos_new.keys())
    
    for iteration in range(iterations):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                n1, n2 = nodes[i], nodes[j]
                delta = pos_new[n2] - pos_new[n1]
                dist = np.linalg.norm(delta) + 1e-6
                if dist < min_dist:
                    overlap = (min_dist - dist) / 2.0
                    direction = delta / dist
                    pos_new[n1] -= direction * overlap
                    pos_new[n2] += direction * overlap
                    moved = True
        if not moved:
            break
            
    return {node: tuple(pos_new[node]) for node in nodes}

def generate_ppi_networks():
    print("\n--- Generating Publication-Quality PPI Networks (AD, PD, ALS, Combined) ---")
    features_file = "final_features.csv"
    targets_file = "top_predicted_targets.csv"
    edges_file = "ppi_edges.json"

    if not os.path.exists(features_file) or not os.path.exists(edges_file):
        print("ERROR: Required data files missing for PPI Networks.")
        return

    df_features = pd.read_csv(features_file)
    if os.path.exists(targets_file):
        df_targets = pd.read_csv(targets_file)
        if 'Combined_Probability' in df_targets.columns:
            prob_map = dict(zip(df_targets['Gene'], df_targets['Combined_Probability']))
            df_features['Combined_Probability'] = df_features['Gene'].map(prob_map)
    
    if 'Combined_Probability' not in df_features.columns:
        df_features['Combined_Probability'] = 0.75
    else:
        df_features['Combined_Probability'] = df_features['Combined_Probability'].fillna(0.75)

    with open(edges_file, 'r') as f:
        all_ppi_edges = json.load(f)

    diseases = [
        {
            "key": "ALS",
            "title": "Amyotrophic Lateral Sclerosis (ALS) Functional PPI Network",
            "score_col": "DisGeNET_ALS_Score",
            "base_color": "#DC2626",      # High Priority (Red)
            "mid_color": "#F87171",       # Mid Priority
            "light_color": "#FCA5A5",     # Standard
            "border_color": "#991B1B",
            "top_gene_override": "SOD1",
            "filename": "ALS_PPI_Network",
            "k_val": 1.6,
            "min_dist": 0.24,
            "seed": 101
        },
        {
            "key": "PD",
            "title": "Parkinson's Disease (PD) Functional PPI Network",
            "score_col": "DisGeNET_PD_Score",
            "base_color": "#16A34A",      # High Priority (Green)
            "mid_color": "#4ADE80",
            "light_color": "#86EFAC",
            "border_color": "#166534",
            "top_gene_override": "SNCA",
            "filename": "PD_PPI_Network",
            "k_val": 1.6,
            "min_dist": 0.24,
            "seed": 42
        },
        {
            "key": "AD",
            "title": "Alzheimer's Disease (AD) Functional PPI Network",
            "score_col": "DisGeNET_AD_Score",
            "base_color": "#0284C7",      # High Priority (Blue)
            "mid_color": "#38BDF8",
            "light_color": "#7DD3FC",
            "border_color": "#075985",
            "top_gene_override": "APOE",
            "filename": "AD_PPI_Network",
            "k_val": 1.6,
            "min_dist": 0.24,
            "seed": 50
        },
        {
            "key": "Combined",
            "title": "Combined Multi-Disease Cross-Disorder PPI Network",
            "score_col": "Max_DisGeNET_Score",
            "base_color": "#9333EA",      # High Priority (Purple)
            "mid_color": "#C084FC",
            "light_color": "#E9D5FF",
            "border_color": "#6B21A8",
            "top_gene_override": "SNCA",
            "filename": "Combined_PPI_Network",
            "k_val": 0.85,
            "min_dist": 0.16,
            "seed": 202
        }
    ]

    min_confidence = 700
    threshold_decimal = min_confidence / 1000.0

    for d_info in diseases:
        disease_key = d_info["key"]
        
        if disease_key == "AD":
            filter_mask = (df_features['DisGeNET_AD_Score'] > 0)
        elif disease_key == "PD":
            filter_mask = (df_features['DisGeNET_PD_Score'] > 0)
        elif disease_key == "ALS":
            filter_mask = (df_features['DisGeNET_ALS_Score'] > 0)
        else:
            filter_mask = pd.Series(True, index=df_features.index)

        df_sub = df_features[filter_mask].copy()

        # Build Graph
        G_full = nx.Graph()
        for g in df_features['Gene']:
            G_full.add_node(g)
        for e in all_ppi_edges:
            G_full.add_edge(e['source'], e['target'], weight=e['weight'])

        sub_nodes = set(df_sub['Gene'])
        G_sub = G_full.subgraph(sub_nodes).copy()

        edges_to_remove = [(u, v) for u, v, d in G_sub.edges(data=True) if d.get('weight', 0.5) < threshold_decimal]
        G_sub.remove_edges_from(edges_to_remove)

        top_target_gene = d_info.get("top_gene_override")

        # Initial spring layout
        pos_raw = nx.spring_layout(G_sub, seed=d_info["seed"], k=d_info["k_val"], iterations=500)
        pos = push_apart_nodes(pos_raw, min_dist=d_info["min_dist"], iterations=450)

        # Setup 24 x 20 inch canvas for maximum resolution and space
        fig, ax = plt.subplots(figsize=(24, 20), dpi=600)
        fig.patch.set_facecolor('#FFFFFF')
        ax.set_facecolor('#FFFFFF')

        # Node properties (2x larger node size)
        node_sizes = []
        node_colors = []
        node_border_colors = []
        node_border_widths = []
        labels = {}

        for node in G_sub.nodes():
            row = df_sub[df_sub['Gene'] == node].iloc[0]
            prob = row['Combined_Probability']
            is_top = (node == top_target_gene)

            # Node size approximately 2x larger
            base_size = int(1400 + (prob ** 2) * 2200)
            size = int(base_size * 1.8) if is_top else base_size
            node_sizes.append(size)

            if is_top:
                node_colors.append('#F59E0B')       # Amber/Gold Hub
                node_border_colors.append('#B45309') # Dark Amber Border
                node_border_widths.append(5.0)
                labels[node] = f"★ {node}\n(Top Target Driver)"
            else:
                if prob >= 0.9:
                    c = d_info["base_color"]
                elif prob >= 0.8:
                    c = d_info["mid_color"]
                else:
                    c = d_info["light_color"]
                node_colors.append(c)
                node_border_colors.append(d_info["border_color"])
                node_border_widths.append(2.8)
                labels[node] = node

        # Increased edge thickness with confidence scaling
        edge_weights = [G_sub[u][v]['weight'] for u, v in G_sub.edges()]
        edge_widths = [2.2 + ((w - threshold_decimal) / (1.0 - threshold_decimal + 1e-5)) * 6.0 for w in edge_weights]
        edge_alphas = [0.35 + (w * 0.45) for w in edge_weights]

        for (u, v), w, alpha in zip(G_sub.edges(), edge_widths, edge_alphas):
            nx.draw_networkx_edges(
                G_sub, pos, edgelist=[(u, v)], width=w,
                alpha=alpha, edge_color='#475569', ax=ax
            )

        # Draw Nodes
        nx.draw_networkx_nodes(
            G_sub, pos, node_size=node_sizes, node_color=node_colors,
            linewidths=node_border_widths, edgecolors=node_border_colors, ax=ax
        )

        # Draw Labels with enhanced font sizes (Top: 16-18 pt, Other: 13-14 pt)
        for node, (x, y) in pos.items():
            is_top = (node == top_target_gene)
            font_size = 17.0 if is_top else 13.5
            font_weight = 'bold'
            txt_color = '#78350F' if is_top else '#0F172A'
            
            if is_top:
                bbox_props = dict(
                    boxstyle="round,pad=0.45",
                    fc="#FEF3C7",
                    ec="#B45309",
                    lw=2.5,
                    alpha=0.98
                )
            else:
                bbox_props = dict(
                    boxstyle="round,pad=0.25",
                    fc="#FFFFFF",
                    ec="#94A3B8",
                    lw=1.2,
                    alpha=0.94
                )
            
            ax.text(
                x, y, labels[node], fontsize=font_size, fontweight=font_weight,
                ha='center', va='center', color=txt_color, bbox=bbox_props,
                zorder=10
            )

        # Title & Subtitle
        ax.set_title(
            f"{d_info['title']}\n"
            f"Nodes: {len(G_sub.nodes())} Target Proteins | Edges: {len(G_sub.edges())} Physical Interactions (STRING Confidence ≥ {min_confidence}/1000)",
            fontsize=20, fontweight='bold', pad=25, color='#0F172A'
        )

        # Publication Legend
        legend_patches = [
            mpatches.Patch(color='#F59E0B', label=f'★ Primary Target Driver ({top_target_gene})'),
            mpatches.Patch(color=d_info["base_color"], label='High Priority Target (Probability ≥ 0.90)'),
            mpatches.Patch(color=d_info["mid_color"], label='Moderate Priority Target (0.80 - 0.89)'),
            mpatches.Patch(color=d_info["light_color"], label='Standard Network Target (< 0.80)')
        ]
        legend = ax.legend(
            handles=legend_patches, loc='lower right', frameon=True,
            facecolor='#F8FAFC', edgecolor='#CBD5E1', framealpha=0.96, fontsize=14, borderpad=1.0
        )
        legend.get_frame().set_linewidth(1.5)

        ax.margins(0.14)
        plt.axis('off')
        plt.tight_layout()

        save_fig_all_formats(fig, d_info["filename"])
        plt.close()

# ==============================================================================
# 2. FEATURE IMPORTANCE FIGURES
# ==============================================================================

def generate_feature_importance_figures():
    print("\n--- Generating Publication-Quality Feature Importance Figures ---")
    features_file = "final_features.csv"
    if not os.path.exists(features_file):
        print("ERROR: final_features.csv missing.")
        return

    df = pd.read_csv(features_file)

    abs_lfc_sum = df['Expression_AD_LFC'].abs() + df['Expression_PD_LFC'].abs() + df['Expression_ALS_LFC'].abs()

    def min_max_normalize(series):
        min_val = series.min()
        max_val = series.max()
        if max_val - min_val == 0:
            return pd.Series(0.0, index=series.index)
        return (series - min_val) / (max_val - min_val)

    norm_multi_freq = min_max_normalize(df['Multi_Disease_Frequency'])
    norm_max_disgenet = min_max_normalize(df['Max_DisGeNET_Score'])
    norm_degree = min_max_normalize(df['Degree_Centrality'])
    norm_lfc = min_max_normalize(abs_lfc_sum)

    df['Composite_Priority_Score'] = (norm_multi_freq + norm_max_disgenet + norm_degree + norm_lfc) / 4.0
    threshold = df['Composite_Priority_Score'].quantile(0.70)
    df['Is_High_Potential_Target'] = (df['Composite_Priority_Score'] >= threshold).astype(int)

    drop_cols = ['Gene', 'Composite_Priority_Score', 'Is_High_Potential_Target']
    feature_cols = [col for col in df.columns if col not in drop_cols]

    X = df[feature_cols]
    y = df['Is_High_Potential_Target']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf_final = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_final.fit(X_scaled, y)

    xgb_final = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric='logloss', random_state=42)
    xgb_final.fit(X_scaled, y)

    importances_df = pd.DataFrame({
        'Feature': feature_cols,
        'RandomForest': rf_final.feature_importances_,
        'XGBoost': xgb_final.feature_importances_
    })
    importances_df['Average_Importance'] = (importances_df['RandomForest'] + importances_df['XGBoost']) / 2.0
    importances_df = importances_df.sort_values(by='Average_Importance', ascending=True)

    # Figure 1: Dual Feature Importance Comparison (RF vs XGBoost)
    fig, ax = plt.subplots(figsize=(14, 9.5), dpi=600)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    y_pos = np.arange(len(importances_df))
    width = 0.38

    color_rf = '#1E64B7'   # IEEE Royal Blue
    color_xgb = '#16A34A'  # IEEE Forest Green

    bars_rf = ax.barh(
        y_pos - width/2, importances_df['RandomForest'], width,
        label='Random Forest', color=color_rf, edgecolor='#1E3A8A', linewidth=1.0, alpha=0.92
    )
    bars_xgb = ax.barh(
        y_pos + width/2, importances_df['XGBoost'], width,
        label='XGBoost', color=color_xgb, edgecolor='#14532D', linewidth=1.0, alpha=0.92
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(importances_df['Feature'], fontsize=13, fontweight='semibold', color='#0F172A')
    ax.set_xlabel('Feature Importance Score', fontsize=16, fontweight='bold', color='#0F172A', labelpad=14)
    ax.set_ylabel('Biological & Topological Features', fontsize=16, fontweight='bold', color='#0F172A', labelpad=14)
    ax.set_title('Feature Importance Comparison: Random Forest vs. XGBoost', fontsize=18, fontweight='bold', pad=20, color='#0F172A')

    ax.tick_params(axis='x', labelsize=13, colors='#1E293B', length=6, width=1.2)
    ax.tick_params(axis='y', labelsize=13, colors='#0F172A', length=0)

    ax.grid(axis='x', linestyle='--', alpha=0.6, color='#CBD5E1', linewidth=1.2)
    ax.set_axisbelow(True)

    legend = ax.legend(
        loc='upper right', frameon=True, facecolor='#F8FAFC',
        edgecolor='#CBD5E1', framealpha=0.96, fontsize=14, borderpad=1.0
    )
    legend.get_frame().set_linewidth(1.5)

    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_color('#94A3B8')
        ax.spines[spine].set_linewidth(1.4)

    plt.tight_layout()
    save_fig_all_formats(fig, "Feature_Importance_Comparison")
    plt.close()

# ==============================================================================
# 3. THERAPEUTIC TARGET FIGURES
# ==============================================================================

def generate_therapeutic_target_figures():
    print("\n--- Generating Publication-Quality Therapeutic Target Figures ---")
    csv_path = "top_predicted_targets.csv"
    if not os.path.exists(csv_path):
        print("ERROR: top_predicted_targets.csv missing.")
        return

    df = pd.read_csv(csv_path)
    df_top10 = df.head(10).copy()

    # 1. High Resolution Scientific Publication Table
    table_data = []
    for idx, row in df_top10.iterrows():
        table_data.append([
            str(row['Gene']),
            f"{row['Combined_Probability']:.4f}",
            f"{row['Composite_Priority_Score']:.4f}",
            str(row['Degree_Centrality']),
            str(int(row['Multi_Disease_Frequency'])),
            str(int(row['Reactome_Pathway_Count']))
        ])

    col_labels = ['Gene', 'Combined Prob', 'Priority Score', 'Degree Cent', 'Multi-Disease Freq', 'Reactome Pathways']

    fig_w, fig_h = 16, 11
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=600)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    ax.axis('off')

    card_box = FancyBboxPatch(
        (0.015, 0.02), 0.97, 0.96,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        ec="#CBD5E1", fc="#FFFFFF", linewidth=1.8,
        transform=ax.transAxes, zorder=0
    )
    ax.add_patch(card_box)

    ax.text(
        0.045, 0.92, "Top Prioritized Hub Candidates",
        transform=ax.transAxes,
        fontsize=24, fontweight='bold', color='#0F172A',
        ha='left', va='top', zorder=10
    )

    col_widths = [0.10, 0.15, 0.15, 0.26, 0.18, 0.16]

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        colWidths=col_widths,
        loc='center',
        cellLoc='center',
        bbox=[0.045, 0.06, 0.91, 0.79]
    )

    table.auto_set_font_size(False)

    header_bg = '#F1F5F9'
    header_txt_color = '#0369A1'
    alt_row_bg = '#F8FAFC'
    border_color = '#E2E8F0'

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_linewidth(1.2)
        cell.set_edgecolor(border_color)
        cell.set_zorder(10)
        
        if row_idx == 0:
            cell.set_facecolor(header_bg)
            cell.get_text().set_color(header_txt_color)
            cell.get_text().set_weight('bold')
            cell.get_text().set_fontsize(14)
            cell.set_edgecolor('#CBD5E1')
            cell.set_linewidth(1.5)
        else:
            cell.get_text().set_color('#0F172A')
            cell.get_text().set_fontsize(13)
            
            if col_idx == 0:
                cell.get_text().set_weight('bold')
                cell.get_text().set_color('#1E293B')
                
            if row_idx % 2 == 0:
                cell.set_facecolor(alt_row_bg)
            else:
                cell.set_facecolor('#FFFFFF')

    plt.tight_layout()
    save_fig_all_formats(fig, "Top_Prioritized_Hubs_Table")
    plt.close()

    # 2. Therapeutic Target Ranking Horizontal Bar Chart
    df_sorted = df_top10.sort_values(by='Combined_Probability', ascending=True)

    fig, ax = plt.subplots(figsize=(14, 8.5), dpi=600)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    y_pos = np.arange(len(df_sorted))
    probs = df_sorted['Combined_Probability']
    scores = df_sorted['Composite_Priority_Score']

    bars1 = ax.barh(y_pos - 0.2, probs, 0.4, label='Combined ML Probability', color='#0284C7', edgecolor='#075985', linewidth=1.0)
    bars2 = ax.barh(y_pos + 0.2, scores, 0.4, label='Composite Priority Score', color='#7E22CE', edgecolor='#581C87', linewidth=1.0)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted['Gene'], fontsize=14, fontweight='bold', color='#0F172A')
    ax.set_xlabel('Score / Probability', fontsize=16, fontweight='bold', color='#0F172A', labelpad=12)
    ax.set_ylabel('Target Genes', fontsize=16, fontweight='bold', color='#0F172A', labelpad=12)
    ax.set_title('Top 10 Prioritized Therapeutic Targets: ML Probabilities & Priority Scores', fontsize=18, fontweight='bold', pad=20, color='#0F172A')

    for bar in bars1:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height()/2, f"{w:.4f}", va='center', fontsize=11, fontweight='bold', color='#0284C7')

    for bar in bars2:
        w = bar.get_width()
        ax.text(w + 0.01, bar.get_y() + bar.get_height()/2, f"{w:.4f}", va='center', fontsize=11, fontweight='bold', color='#7E22CE')

    ax.set_xlim(0, 1.15)
    ax.grid(axis='x', linestyle='--', alpha=0.5, color='#CBD5E1', linewidth=1.0)
    ax.legend(loc='lower right', fontsize=13, frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1')

    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_color('#94A3B8')
        ax.spines[spine].set_linewidth(1.4)

    plt.tight_layout()
    save_fig_all_formats(fig, "Therapeutic_Target_Rankings_BarChart")
    plt.close()

# ==============================================================================
# 4. SHAP FIGURES
# ==============================================================================

def generate_shap_figures():
    print("\n--- Generating Publication-Quality SHAP Figures ---")
    features_file = "final_features.csv"
    if not os.path.exists(features_file):
        print("ERROR: final_features.csv missing for SHAP.")
        return

    df = pd.read_csv(features_file)

    abs_lfc_sum = df['Expression_AD_LFC'].abs() + df['Expression_PD_LFC'].abs() + df['Expression_ALS_LFC'].abs()

    def min_max_normalize(series):
        min_val = series.min()
        max_val = series.max()
        if max_val - min_val == 0:
            return pd.Series(0.0, index=series.index)
        return (series - min_val) / (max_val - min_val)

    norm_multi_freq = min_max_normalize(df['Multi_Disease_Frequency'])
    norm_max_disgenet = min_max_normalize(df['Max_DisGeNET_Score'])
    norm_degree = min_max_normalize(df['Degree_Centrality'])
    norm_lfc = min_max_normalize(abs_lfc_sum)

    df['Composite_Priority_Score'] = (norm_multi_freq + norm_max_disgenet + norm_degree + norm_lfc) / 4.0
    threshold = df['Composite_Priority_Score'].quantile(0.70)
    df['Is_High_Potential_Target'] = (df['Composite_Priority_Score'] >= threshold).astype(int)

    drop_cols = ['Gene', 'Composite_Priority_Score', 'Is_High_Potential_Target']
    feature_cols = [col for col in df.columns if col not in drop_cols]

    X = df[feature_cols]
    y = df['Is_High_Potential_Target']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    xgb_final = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric='logloss', random_state=42)
    xgb_final.fit(X_scaled, y)

    # SHAP Explainer
    explainer = shap.TreeExplainer(xgb_final)
    shap_values = explainer(X_scaled)
    shap_values.feature_names = feature_cols

    # 1. SHAP Feature Importance Summary Bar Plot
    fig, ax = plt.subplots(figsize=(13, 9), dpi=600)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    shap.summary_plot(shap_values, X, show=False, plot_type="bar")
    
    current_fig = plt.gcf()
    current_fig.suptitle("SHAP Global Feature Importance (XGBoost Model)", fontsize=18, fontweight='bold', y=0.98)
    plt.xlabel("mean(|SHAP value|) (Impact on Model Output)", fontsize=15, fontweight='bold', labelpad=12)
    plt.yticks(fontsize=13, fontweight='semibold')
    plt.xticks(fontsize=12)
    plt.tight_layout()

    save_fig_all_formats(current_fig, "SHAP_Summary_Plot_Bar")
    plt.close()

    # 2. SHAP Beeswarm Dot Plot
    fig, ax = plt.subplots(figsize=(14, 9.5), dpi=600)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    shap.summary_plot(shap_values, X, show=False, plot_type="dot")
    
    current_fig = plt.gcf()
    current_fig.suptitle("SHAP Feature Impact & Directionality (Beeswarm Plot)", fontsize=18, fontweight='bold', y=0.98)
    plt.xlabel("SHAP Value (Impact on Log-Odds of Target Classification)", fontsize=15, fontweight='bold', labelpad=12)
    plt.yticks(fontsize=13, fontweight='semibold')
    plt.xticks(fontsize=12)
    plt.tight_layout()

    save_fig_all_formats(current_fig, "SHAP_Summary_Plot_Dot")
    plt.close()

# ==============================================================================
# 5. PROTEIN STRUCTURE FIGURES
# ==============================================================================

def create_pdb_html(pdb_id, pdb_file_path, html_output_path):
    with open(pdb_file_path, 'r', encoding='utf-8') as f:
        pdb_data = f.read()

    pdb_data_js = pdb_data.replace('\\', '\\\\').replace('`', '\\`').replace('$', '\\$')

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{pdb_id} Molecular Visualization</title>
    <script src="https://3dmol.org/build/3Dmol-min.js"></script>
    <style>
        html, body, #container {{
            width: 100%;
            height: 100%;
            margin: 0;
            padding: 0;
            overflow: hidden;
            background-color: #FFFFFF;
        }}
    </style>
</head>
<body>
    <div id="container"></div>
    <script>
        window.onload = function() {{
            let container = document.getElementById('container');
            let viewer = $3Dmol.createViewer(container, {{
                backgroundColor: "white",
                antialias: true
            }});

            let pdbData = `{pdb_data_js}`;
            viewer.addModel(pdbData, "pdb");
            
            viewer.setStyle({{}}, {{
                cartoon: {{
                    color: 'spectrum',
                    style: 'oval',
                    thickness: 0.4,
                    width: 1.2,
                    arrows: true
                }}
            }});
            
            viewer.zoomTo();
            viewer.zoom(0.65);
            viewer.render();
            
            window.isRendered = true;
        }};
    </script>
</body>
</html>
"""
    with open(html_output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

def auto_center_protein_image(img, target_size=(3600, 3600), margin_pct=0.12):
    img_rgb = img.convert('RGB')
    arr = np.array(img_rgb)
    
    mask = np.any(arr < 250, axis=2)
    coords = np.argwhere(mask)
    
    if len(coords) == 0:
        return img

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    cropped = img_rgb.crop((x_min, y_min, x_max + 1, y_max + 1))
    
    w_crop, h_crop = cropped.size
    
    target_w, target_h = target_size
    max_w = int(target_w * (1.0 - 2 * margin_pct))
    max_h = int(target_h * (1.0 - 2 * margin_pct))

    scale = min(max_w / w_crop, max_h / h_crop)
    new_w = max(1, int(w_crop * scale))
    new_h = max(1, int(h_crop * scale))

    resized_cropped = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas = Image.new('RGB', target_size, (255, 255, 255))
    paste_x = (target_w - new_w) // 2
    paste_y = (target_h - new_h) // 2
    
    canvas.paste(resized_cropped, (paste_x, paste_y))
    return canvas

def generate_protein_structure_figures():
    print("\n--- Generating Publication-Quality Protein Structure Figures (SNCA, SOD1, APOE) ---")
    pdb_info = [
        {"gene": "SNCA", "pdb_id": "1XQ8", "pdb_path": "pdb_cache/1XQ8.pdb", "filename": "SNCA_1XQ8_PDB_Structure"},
        {"gene": "SOD1", "pdb_id": "1SPD", "pdb_path": "pdb_cache/1SPD.pdb", "filename": "SOD1_1SPD_PDB_Structure"},
        {"gene": "APOE", "pdb_id": "1LE4", "pdb_path": "pdb_path/1LE4.pdb" if os.path.exists("pdb_path/1LE4.pdb") else "pdb_cache/1LE4.pdb", "filename": "APOE_1LE4_PDB_Structure"}
    ]

    temp_dir = "scratch/pdb_htmls"
    os.makedirs(temp_dir, exist_ok=True)

    options = EdgeOptions()
    options.add_argument('--headless')
    options.add_argument('--disable-gpu')
    options.add_argument('--force-device-scale-factor=1.0')
    options.add_argument('--window-size=3600,3600')

    driver = webdriver.Edge(options=options)

    try:
        for info in pdb_info:
            gene = info["gene"]
            pdb_id = info["pdb_id"]
            pdb_path = info["pdb_path"]
            base_filename = info["filename"]

            if not os.path.exists(pdb_path):
                print(f"ERROR: PDB file {pdb_path} missing.")
                continue

            html_file = os.path.join(temp_dir, f"{gene}_{pdb_id}.html")
            create_pdb_html(pdb_id, pdb_path, html_file)

            abs_html_path = os.path.abspath(html_file).replace('\\', '/')
            file_url = f"file:///{abs_html_path}"

            driver.get(file_url)
            
            for _ in range(20):
                ready = driver.execute_script("return window.isRendered === true;")
                if ready:
                    break
                time.sleep(0.5)
            time.sleep(2)

            raw_screenshot_path = os.path.join(temp_dir, f"{gene}_raw.png")
            driver.save_screenshot(raw_screenshot_path)

            img_raw = Image.open(raw_screenshot_path)

            img_centered = auto_center_protein_image(img_raw, target_size=(3600, 3600), margin_pct=0.12)

            enhancer_contrast = ImageEnhance.Contrast(img_centered)
            img_enhanced = enhancer_contrast.enhance(1.05)
            enhancer_sharpness = ImageEnhance.Sharpness(img_enhanced)
            img_final = enhancer_sharpness.enhance(1.10)

            # Export PNG (600 DPI) to Publication_Quality_Figures
            png_600_path = os.path.join(PUB_DIR, f"{base_filename}.png")
            img_final.save(png_600_path, dpi=(600, 600))

            # Render Matplotlib figure containing the crystal clear image to generate true vector SVG & PDF wrapper
            fig, ax = plt.subplots(figsize=(10, 10), dpi=600)
            fig.patch.set_facecolor('#FFFFFF')
            ax.set_facecolor('#FFFFFF')
            ax.imshow(img_final)
            ax.axis('off')
            ax.set_title(f"{gene} ({pdb_id}) 3D Molecular Structure", fontsize=16, fontweight='bold', pad=15, color='#0F172A')
            
            svg_path = os.path.join(PUB_DIR, f"{base_filename}.svg")
            pdf_path = os.path.join(PUB_DIR, f"{base_filename}.pdf")

            fig.savefig(svg_path, format='svg', bbox_inches='tight', facecolor='#FFFFFF', edgecolor='none')
            fig.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor='#FFFFFF', edgecolor='none')
            plt.close(fig)

            print(f"  [SAVED] {base_filename} -> PNG (600 DPI), SVG, PDF")

    finally:
        driver.quit()

# ==============================================================================
# 6. ZIP ARCHIVE GENERATOR
# ==============================================================================

def create_publication_zip():
    print("\n--- Creating Publication_Quality_Figures.zip Archive ---")
    zip_path = "Publication_Quality_Figures.zip"
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(PUB_DIR):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, os.path.dirname(PUB_DIR))
                zipf.write(file_path, arcname)

    print(f"\nSUCCESS! Created zip archive: {zip_path}")
    print(f"Archive size: {os.path.getsize(zip_path) / (1024 * 1024):.2f} MB")

def main():
    print("==================================================================")
    print("STARTING COMPLETE PUBLICATION-QUALITY FIGURE REGENERATION PIPELINE")
    print("==================================================================")

    generate_ppi_networks()
    generate_feature_importance_figures()
    generate_therapeutic_target_figures()
    generate_shap_figures()
    generate_protein_structure_figures()
    create_publication_zip()

    print("\n==================================================================")
    print("ALL PUBLICATION FIGURES REGENERATED AND ZIPPED SUCCESSFULLY!")
    print("==================================================================")

if __name__ == "__main__":
    main()
