import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def generate_high_res_feature_importance():
    # Set default matplotlib configuration for IEEE publication standard
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['text.antialiased'] = True

    features_file = "final_features.csv"
    if not os.path.exists(features_file):
        print(f"ERROR: {features_file} not found.")
        return

    df = pd.read_csv(features_file)

    # Re-create Composite Priority Index for target definition exactly as in 02_machine_learning.py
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

    # Fit Random Forest and XGBoost models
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

    # Create high-resolution figure (12x8.5 inches at 600 DPI = 7200 x 5100 pixels)
    fig, ax = plt.subplots(figsize=(12, 8.5), dpi=600)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    y_pos = np.arange(len(importances_df))
    width = 0.38

    # Professional publication palette: Blue (Random Forest), Green (XGBoost)
    color_rf = '#1E64B7'   # Crisp IEEE Royal Blue
    color_xgb = '#16A34A'  # Crisp IEEE Forest Green

    bars_rf = ax.barh(
        y_pos - width/2, importances_df['RandomForest'], width,
        label='Random Forest', color=color_rf, edgecolor='#1E3A8A', linewidth=0.8, alpha=0.92
    )
    bars_xgb = ax.barh(
        y_pos + width/2, importances_df['XGBoost'], width,
        label='XGBoost', color=color_xgb, edgecolor='#14532D', linewidth=0.8, alpha=0.92
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(importances_df['Feature'], fontsize=11.5, fontweight='semibold', color='#0F172A')
    ax.set_xlabel('Feature Importance Score', fontsize=14, fontweight='bold', color='#0F172A', labelpad=12)
    ax.set_ylabel('Biological & Topological Features', fontsize=14, fontweight='bold', color='#0F172A', labelpad=12)
    ax.set_title('Feature Importance Comparison: Random Forest vs. XGBoost', fontsize=16, fontweight='bold', pad=18, color='#0F172A')

    # Tick styling
    ax.tick_params(axis='x', labelsize=11, colors='#1E293B', length=6, width=1.2)
    ax.tick_params(axis='y', labelsize=11.5, colors='#0F172A', length=0)

    # Gridlines
    ax.grid(axis='x', linestyle='--', alpha=0.6, color='#CBD5E1', linewidth=1.0)
    ax.set_axisbelow(True)

    # Upper right legend with high contrast & legibility
    legend = ax.legend(
        loc='upper right', frameon=True, facecolor='#F8FAFC',
        edgecolor='#CBD5E1', framealpha=0.96, fontsize=12, borderpad=0.8
    )
    legend.get_frame().set_linewidth(1.2)

    # Clean borders
    for spine in ['top', 'right', 'bottom', 'left']:
        ax.spines[spine].set_color('#94A3B8')
        ax.spines[spine].set_linewidth(1.2)

    plt.tight_layout()

    # Save to root feature_importance.png
    out_root = "feature_importance.png"
    plt.savefig(out_root, dpi=600, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"Successfully exported 600 DPI feature importance chart to: {out_root}")

    # Also save to high_res_paper_images directory
    out_dir = "high_res_paper_images"
    os.makedirs(out_dir, exist_ok=True)
    
    png_600 = os.path.join(out_dir, "Feature_Importance_600DPI.png")
    png_300 = os.path.join(out_dir, "Feature_Importance_300DPI.png")
    svg_path = os.path.join(out_dir, "Feature_Importance_Vector.svg")
    pdf_path = os.path.join(out_dir, "Feature_Importance_HighRes.pdf")

    plt.savefig(png_600, dpi=600, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig(png_300, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig(svg_path, format='svg', bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, format='pdf', bbox_inches='tight', facecolor=fig.get_facecolor())
    
    print(f"Saved copies to {out_dir}: PNG 600DPI, PNG 300DPI, SVG, PDF.")
    plt.close()

if __name__ == "__main__":
    generate_high_res_feature_importance()
