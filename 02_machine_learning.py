import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

def main():
    print("==================================================================")
    print("STARTING PHASE 5: MACHINE LEARNING & PREDICTIVE MODELING")
    print("==================================================================")

    # 1. Load Data
    features_file = "final_features.csv"
    if not os.path.exists(features_file):
        print(f"ERROR: {features_file} not found. Please run the feature engineering pipeline first.")
        return

    print(f"Loading feature dataset from {features_file}...")
    df = pd.read_csv(features_file)
    print(f"Loaded dataset with {len(df)} proteins and {df.shape[1]} columns.")

    # 2. Target Variable Engineering
    print("\n--- STEP 1: Engineering Target Label (Composite Priority Index) ---")
    
    # Calculate sum of absolute log fold changes across the three diseases
    abs_lfc_sum = df['Expression_AD_LFC'].abs() + df['Expression_PD_LFC'].abs() + df['Expression_ALS_LFC'].abs()

    # Normalization helper (min-max)
    def min_max_normalize(series):
        min_val = series.min()
        max_val = series.max()
        if max_val - min_val == 0:
            return pd.Series(0.0, index=series.index)
        return (series - min_val) / (max_val - min_val)

    # Normalize components
    norm_multi_freq = min_max_normalize(df['Multi_Disease_Frequency'])
    norm_max_disgenet = min_max_normalize(df['Max_DisGeNET_Score'])
    norm_degree = min_max_normalize(df['Degree_Centrality'])
    norm_lfc = min_max_normalize(abs_lfc_sum)

    # Compute composite priority score as the mean of the normalized biological and topological features
    df['Composite_Priority_Score'] = (norm_multi_freq + norm_max_disgenet + norm_degree + norm_lfc) / 4.0

    # Binary label: top 30% of priority score -> 1, rest -> 0
    threshold = df['Composite_Priority_Score'].quantile(0.70)
    df['Is_High_Potential_Target'] = (df['Composite_Priority_Score'] >= threshold).astype(int)

    num_targets = df['Is_High_Potential_Target'].sum()
    print(f"Composite priority score threshold (70th percentile): {threshold:.4f}")
    print(f"Label distribution: {num_targets} targets (1), {len(df) - num_targets} non-targets (0)")

    # 3. Preprocessing
    # Separate features and target
    drop_cols = ['Gene', 'Composite_Priority_Score', 'Is_High_Potential_Target']
    feature_cols = [col for col in df.columns if col not in drop_cols]
    
    X = df[feature_cols]
    y = df['Is_High_Potential_Target']

    print(f"\nFeatures selected for training ({len(feature_cols)} total):")
    for idx, f_col in enumerate(feature_cols):
         print(f"  {idx+1}. {f_col}")

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 4. Model Training & Cross-Validation
    print("\n--- STEP 2: Running 5-Fold Stratified Cross-Validation ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Dictionaries to store CV performance metrics
    rf_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'roc_auc': []}
    xgb_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'roc_auc': []}

    fold = 0
    for train_idx, val_idx in cv.split(X_scaled, y):
        fold += 1
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        # 4.1 Random Forest fold training
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_preds = rf.predict(X_val)
        rf_probs = rf.predict_proba(X_val)[:, 1]

        rf_metrics['accuracy'].append(accuracy_score(y_val, rf_preds))
        rf_metrics['precision'].append(precision_score(y_val, rf_preds, zero_division=0))
        rf_metrics['recall'].append(recall_score(y_val, rf_preds, zero_division=0))
        rf_metrics['f1'].append(f1_score(y_val, rf_preds, zero_division=0))
        rf_metrics['roc_auc'].append(roc_auc_score(y_val, rf_probs))

        # 4.2 XGBoost fold training
        xgb = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric='logloss', random_state=42)
        xgb.fit(X_train, y_train)
        xgb_preds = xgb.predict(X_val)
        xgb_probs = xgb.predict_proba(X_val)[:, 1]

        xgb_metrics['accuracy'].append(accuracy_score(y_val, xgb_preds))
        xgb_metrics['precision'].append(precision_score(y_val, xgb_preds, zero_division=0))
        xgb_metrics['recall'].append(recall_score(y_val, xgb_preds, zero_division=0))
        xgb_metrics['f1'].append(f1_score(y_val, xgb_preds, zero_division=0))
        xgb_metrics['roc_auc'].append(roc_auc_score(y_val, xgb_probs))

        print(f"  Fold {fold} - RF ROC-AUC: {rf_metrics['roc_auc'][-1]:.4f} | XGB ROC-AUC: {xgb_metrics['roc_auc'][-1]:.4f}")

    # Calculate average metrics
    avg_rf = {k: np.mean(v) for k, v in rf_metrics.items()}
    avg_xgb = {k: np.mean(v) for k, v in xgb_metrics.items()}

    print("\nMean Cross-Validation Performance:")
    print(f"  Random Forest -> Accuracy: {avg_rf['accuracy']:.4f}, ROC-AUC: {avg_rf['roc_auc']:.4f}, F1: {avg_rf['f1']:.4f}")
    print(f"  XGBoost       -> Accuracy: {avg_xgb['accuracy']:.4f}, ROC-AUC: {avg_xgb['roc_auc']:.4f}, F1: {avg_xgb['f1']:.4f}")

    # 5. Fit Final Models & Extract Predictions
    print("\n--- STEP 3: Training Final Models on Complete Dataset ---")
    rf_final = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_final.fit(X_scaled, y)
    rf_all_probs = rf_final.predict_proba(X_scaled)[:, 1]

    xgb_final = XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, eval_metric='logloss', random_state=42)
    xgb_final.fit(X_scaled, y)
    xgb_all_probs = xgb_final.predict_proba(X_scaled)[:, 1]

    # Add predictions back to DataFrame
    df['RF_Probability'] = rf_all_probs
    df['XGB_Probability'] = xgb_all_probs
    df['Combined_Probability'] = (rf_all_probs + xgb_all_probs) / 2.0

    # 6. Save Rankings
    print("\n--- STEP 4: Ranking Proteins and Saving Top Targets ---")
    ranked_df = df.sort_values(by='Combined_Probability', ascending=False)
    
    # Save top 15 hub proteins
    top_15 = ranked_df.head(15)[['Gene', 'RF_Probability', 'XGB_Probability', 'Combined_Probability', 'Composite_Priority_Score'] + feature_cols]
    top_15.to_csv("top_predicted_targets.csv", index=False)
    print("SUCCESS! Saved top 15 predicted targets to 'top_predicted_targets.csv'")
    
    # Print preview
    print("\nTop 5 Candidates Preview:")
    for idx, row in top_15.head(5).iterrows():
        print(f"  {row['Gene']}: Combined Prob = {row['Combined_Probability']:.4f} | Priority Score = {row['Composite_Priority_Score']:.4f}")

    # 7. Feature Importance Visualization
    print("\n--- STEP 5: Generating and Saving Feature Importance Plot ---")
    importances_df = pd.DataFrame({
        'Feature': feature_cols,
        'RandomForest': rf_final.feature_importances_,
        'XGBoost': xgb_final.feature_importances_
    })
    importances_df['Average_Importance'] = (importances_df['RandomForest'] + importances_df['XGBoost']) / 2.0
    importances_df = importances_df.sort_values(by='Average_Importance', ascending=True)

    # Plot
    plt.figure(figsize=(12, 8))
    y_pos = np.arange(len(importances_df))
    width = 0.35

    plt.barh(y_pos - width/2, importances_df['RandomForest'], width, label='Random Forest', color='#3498db')
    plt.barh(y_pos + width/2, importances_df['XGBoost'], width, label='XGBoost', color='#e67e22')

    plt.yticks(y_pos, importances_df['Feature'])
    plt.xlabel('Importance Score')
    plt.ylabel('Features')
    plt.title('Feature Importances: Random Forest vs XGBoost')
    plt.legend(loc='lower right')
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()

    plt.savefig('feature_importance.png', dpi=300)
    plt.close()
    print("SUCCESS! Saved feature importance chart to 'feature_importance.png'")

    # 8. Save Metrics Log
    print("\n--- STEP 6: Saving Metrics Summary ---")
    metrics_content = f"""==================================================================
PHASE 5: MACHINE LEARNING MODEL EVALUATION SUMMARY
==================================================================

1. Dataset & Label Distribution
-------------------------------
Total Proteins Analyzed: {len(df)}
Proxy Targets Labeled (Class 1): {num_targets} (Top 30% Priority Score)
Non-Targets Labeled (Class 0): {len(df) - num_targets}
Composite Priority Threshold (70th percentile): {threshold:.4f}

2. Cross-Validation Performance (Stratified 5-Fold)
--------------------------------------------------
RANDOM FOREST:
  - Accuracy:  {avg_rf['accuracy']:.4f}
  - Precision: {avg_rf['precision']:.4f}
  - Recall:    {avg_rf['recall']:.4f}
  - F1-Score:  {avg_rf['f1']:.4f}
  - ROC-AUC:   {avg_rf['roc_auc']:.4f}

XGBOOST:
  - Accuracy:  {avg_xgb['accuracy']:.4f}
  - Precision: {avg_xgb['precision']:.4f}
  - Recall:    {avg_xgb['recall']:.4f}
  - F1-Score:  {avg_xgb['f1']:.4f}
  - ROC-AUC:   {avg_xgb['roc_auc']:.4f}

3. Key Target Prioritization Methodology
-----------------------------------------
Proxy targets were defined by a Composite Priority Score combining DisGeNET disease association, 
local STRING network degree centrality, and case-control expression Log Fold Changes across 
Alzheimer's (GSE5281), Parkinson's (GSE7621), and ALS (GSE112680). 

Random Forest and XGBoost classifiers were trained to predict this composite potential. 
Candidates are ranked by their average out-of-fold/full-fit prediction probabilities.

Top 15 prioritized candidates are exported to 'top_predicted_targets.csv'.
Visual comparison of driver features exported to 'feature_importance.png'.

Generated on: 2026-07-21
==================================================================
"""
    with open("ml_metrics.txt", "w", encoding="utf-8") as f:
        f.write(metrics_content)
    print("SUCCESS! Saved metrics log to 'ml_metrics.txt'")
    
    print("\n==================================================================")
    print("PHASE 5 ML PIPELINE SUCCESSFULLY COMPLETED!")
    print("==================================================================")

if __name__ == "__main__":
    main()
