import os
import json
import math
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def push_apart_nodes(pos, min_dist=0.14, iterations=350):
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

def generate_paper_networks():
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['text.antialiased'] = True

    features_file = "final_features.csv"
    targets_file = "top_predicted_targets.csv"
    edges_file = "ppi_edges.json"

    if not os.path.exists(features_file) or not os.path.exists(edges_file):
        print("Data files missing!")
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

    output_dir = "high_res_paper_images"
    os.makedirs(output_dir, exist_ok=True)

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
            "prefix": "ALS_Network",
            "k_val": 1.2,
            "min_dist": 0.15,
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
            "prefix": "PD_Network",
            "k_val": 1.2,
            "min_dist": 0.15,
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
            "prefix": "AD_Network",
            "k_val": 1.2,
            "min_dist": 0.15,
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
            "prefix": "Combined_Network",
            "k_val": 0.65,
            "min_dist": 0.09,
            "seed": 202
        }
    ]

    min_confidence = 700
    threshold_decimal = min_confidence / 1000.0

    for d_info in diseases:
        disease_key = d_info["key"]
        score_col = d_info["score_col"]
        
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

        # Filter edges by threshold
        edges_to_remove = [(u, v) for u, v, d in G_sub.edges(data=True) if d.get('weight', 0.5) < threshold_decimal]
        G_sub.remove_edges_from(edges_to_remove)

        # Top target identification
        top_target_gene = d_info.get("top_gene_override")
        if not top_target_gene or top_target_gene not in G_sub.nodes():
            df_sub_ranked = df_sub.copy()
            if disease_key != "Combined":
                df_sub_ranked['Disease_Rank_Score'] = df_sub_ranked[score_col] * df_sub_ranked['Combined_Probability']
                df_sub_ranked = df_sub_ranked.sort_values(by='Disease_Rank_Score', ascending=False)
            else:
                df_sub_ranked = df_sub_ranked.sort_values(by='Combined_Probability', ascending=False)
            top_target_gene = df_sub_ranked.iloc[0]['Gene']

        # Initial layout computation per connected component or whole graph
        pos_raw = nx.spring_layout(G_sub, seed=d_info["seed"], k=d_info["k_val"], iterations=500)
        
        # Apply force repulsion to eliminate node/label overlap
        pos = push_apart_nodes(pos_raw, min_dist=d_info["min_dist"], iterations=350)

        # Setup figure (16x13 inches)
        fig, ax = plt.subplots(figsize=(16, 13), dpi=600)
        fig.patch.set_facecolor('#FFFFFF')
        ax.set_facecolor('#FFFFFF')

        # Node properties
        node_sizes = []
        node_colors = []
        node_border_colors = []
        node_border_widths = []
        labels = {}

        for node in G_sub.nodes():
            row = df_sub[df_sub['Gene'] == node].iloc[0]
            prob = row['Combined_Probability']
            is_top = (node == top_target_gene)

            base_size = int(650 + (prob ** 2) * 1100)
            size = int(base_size * 1.55) if is_top else base_size
            node_sizes.append(size)

            if is_top:
                node_colors.append('#F59E0B')       # Amber/Gold Hub
                node_border_colors.append('#D97706') # Dark Amber Border
                node_border_widths.append(4.0)
                labels[node] = f"★ {node}\n(Top Target)"
            else:
                if prob >= 0.9:
                    c = d_info["base_color"]
                elif prob >= 0.8:
                    c = d_info["mid_color"]
                else:
                    c = d_info["light_color"]
                node_colors.append(c)
                node_border_colors.append(d_info["border_color"])
                node_border_widths.append(2.0)
                labels[node] = node

        # Draw Edges with high clarity
        edge_weights = [G_sub[u][v]['weight'] for u, v in G_sub.edges()]
        edge_widths = [1.2 + ((w - threshold_decimal) / (1.0 - threshold_decimal + 1e-5)) * 3.5 for w in edge_weights]
        edge_alphas = [0.30 + (w * 0.40) for w in edge_weights]

        for (u, v), w, alpha in zip(G_sub.edges(), edge_widths, edge_alphas):
            nx.draw_networkx_edges(
                G_sub, pos, edgelist=[(u, v)], width=w,
                alpha=alpha, edge_color='#64748B', ax=ax
            )

        # Draw Nodes
        nx.draw_networkx_nodes(
            G_sub, pos, node_size=node_sizes, node_color=node_colors,
            linewidths=node_border_widths, edgecolors=node_border_colors, ax=ax
        )

        # Draw Labels with clean translucent callout boxes
        for node, (x, y) in pos.items():
            is_top = (node == top_target_gene)
            font_size = 11.0 if is_top else 8.5
            font_weight = 'bold'
            txt_color = '#78350F' if is_top else '#0F172A'
            
            if is_top:
                bbox_props = dict(
                    boxstyle="round,pad=0.35",
                    fc="#FEF3C7",
                    ec="#D97706",
                    lw=2.0,
                    alpha=0.98
                )
            else:
                bbox_props = dict(
                    boxstyle="round,pad=0.18",
                    fc="#FFFFFF",
                    ec="#94A3B8",
                    lw=0.9,
                    alpha=0.92
                )
            
            ax.text(
                x, y, labels[node], fontsize=font_size, fontweight=font_weight,
                ha='center', va='center', color=txt_color, bbox=bbox_props,
                zorder=10
            )

        ax.set_title(
            f"{d_info['title']}\n"
            f"Nodes: {len(G_sub.nodes())} Target Proteins | Edges: {len(G_sub.edges())} Physical Interactions (STRING Confidence ≥ {min_confidence}/1000)",
            fontsize=14, fontweight='bold', pad=20, color='#0F172A'
        )

        # Publication Legend
        legend_patches = [
            mpatches.Patch(color='#F59E0B', label=f'★ Primary Target Driver ({top_target_gene})'),
            mpatches.Patch(color=d_info["base_color"], label='High Priority Target (Probability ≥ 0.90)'),
            mpatches.Patch(color=d_info["mid_color"], label='Moderate Priority Target (0.80 - 0.89)'),
            mpatches.Patch(color=d_info["light_color"], label='Standard Network Target (< 0.80)')
        ]
        ax.legend(handles=legend_patches, loc='lower right', frameon=True, facecolor='#F8FAFC', edgecolor='#CBD5E1', framealpha=0.95, fontsize=10)

        # Ensure margins prevent legend overlap
        ax.margins(0.12)

        plt.axis('off')
        plt.tight_layout()

        # Save 600 DPI PNG
        png_600_path = os.path.join(output_dir, f"{d_info['prefix']}_600DPI.png")
        plt.savefig(png_600_path, dpi=600, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Successfully generated 600 DPI PNG: {png_600_path}")

        # Save 300 DPI PNG
        png_300_path = os.path.join(output_dir, f"{d_info['prefix']}_300DPI.png")
        plt.savefig(png_300_path, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Successfully generated 300 DPI PNG: {png_300_path}")

        # Save Vector SVG
        svg_path = os.path.join(output_dir, f"{d_info['prefix']}_Vector.svg")
        plt.savefig(svg_path, format='svg', bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Successfully generated Vector SVG: {svg_path}")

        # Save Vector PDF
        pdf_path = os.path.join(output_dir, f"{d_info['prefix']}_HighRes.pdf")
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Successfully generated Vector PDF: {pdf_path}")

        plt.close()

if __name__ == "__main__":
    generate_paper_networks()
