import os
import math
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

warnings.filterwarnings("ignore")

# ============================
# HYBRID METAL PREDICTION FUNC (RF + XGB + SVM)
# ============================
def analyze_site_no_dl(site_name, config, drop_na=True, test_size=0.2, random_state=42):
    """
    Predicts metal concentrations using a hybrid RandomForest + XGBoost + SVM average.
    Returns:
      - avg_concentrations: pd.Series (mean predicted concentrations on test set)
      - site_crop_recommendation: str (mode from crop column if exists)
      - metrics: dict (overall and per-target metrics)
      - df_clean: cleaned DataFrame used for modeling (features+targets)
    """
    print("\n" + "="*60)
    print(f" Ș ANALYZING SATELLITE DATA FOR: {site_name.upper()}")
    print("="*60)

    csv_path = config.get("csv")
    if not csv_path or not os.path.exists(csv_path):
        print(f" Error: CSV path '{csv_path}' not found for site {site_name}.")
        return None, None, None, None

    df = pd.read_csv(csv_path)
    print(f"   Loaded {len(df)} rows from '{csv_path}'.")
    print(f"   Columns: {df.columns.tolist()}")

    # Normalize column names (strip)
    df.columns = [c.strip() for c in df.columns]

    # Crop recommendation (mode of common crop columns)
    site_crop_recommendation = "No specific crop recommendation found in data."
    crop_col_candidates = [
        'Top_Crop', 'Dominant_Crop_By_Metal', 'Crops_Grown',
        'crop_recommendation', 'top_crop', 'dominating crop', 'Crops'
    ]
    for col in crop_col_candidates:
        if col in df.columns:
            series = df[col].astype(str).str.strip()
            series = series[series != '']
            if not series.empty:
                site_crop_recommendation = series.mode().iloc[0]
                break

    # Validate features/targets
    features = config.get("features", [])
    targets = config.get("targets", [])
    missing_features = [c for c in features if c not in df.columns]
    missing_targets = [c for c in targets if c not in df.columns]
    if missing_features or missing_targets:
        if missing_features:
            print(f" Error: Missing features: {missing_features}")
        if missing_targets:
            print(f" Error: Missing targets: {missing_targets}")
        return None, site_crop_recommendation, None, None

    # Coerce to numeric
    X = df[features].apply(pd.to_numeric, errors='coerce')
    y = df[targets].apply(pd.to_numeric, errors='coerce')

    # Combine and drop rows with NaNs (Option A)
    combined = pd.concat([X, y], axis=1)
    before = len(combined)
    if drop_na:
        combined = combined.dropna()
    after = len(combined)
    if after == 0:
        print(" Error: No rows left after dropping NaNs.")
        return None, site_crop_recommendation, None, None
    if after < before:
        print(f"   Dropped {before - after} rows due to NaNs in required fields.")

    X = combined[features]
    y = combined[targets]
    df_clean = pd.concat([X, y], axis=1).reset_index(drop=True)

    # Split
    if len(X) < 5:
        print(" Warning: Very small dataset (<5 rows). Metrics may be unreliable.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    if len(y_test) < 2:
        print(" Warning: Test set has fewer than 2 samples; R² may be meaningless.")

    # ----- Random Forest -----
    print("   ...Training Random Forest (regressor)")
    rf = RandomForestRegressor(n_estimators=100, random_state=random_state)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)

    # ----- XGBoost -----
    print("   ...Training XGBoost (regressor, multi-output)")
    xgb = MultiOutputRegressor(XGBRegressor(
        n_estimators=100, learning_rate=0.1, random_state=random_state, verbosity=0
    ))
    xgb.fit(X_train, y_train)
    pred_xgb = xgb.predict(X_test)

    # ----- SVM (SVR, multi-output) -----
    print("   ...Training SVM (SVR, multi-output)")
    # RBF kernel SVM; you can tune C, epsilon, gamma
    svr = MultiOutputRegressor(SVR(kernel='rbf', C=100.0, epsilon=0.1, gamma='scale'))
    svr.fit(X_train, y_train)
    pred_svr = svr.predict(X_test)

    # Hybrid prediction: average of RF + XGB + SVM
    pred_hybrid = (pred_rf + pred_xgb + pred_svr) / 3.0

    # Metrics
    metrics = {}
    try:
        overall_r2 = r2_score(y_test, pred_hybrid)
    except Exception:
        overall_r2 = float('nan')
    metrics['overall_r2'] = overall_r2

    per_target = {}
    for i, tgt in enumerate(targets):
        y_true = y_test.iloc[:, i].values
        y_pred = pred_hybrid[:, i]
        if len(np.unique(y_true)) > 1:
            r2 = r2_score(y_true, y_pred)
        else:
            r2 = float('nan')
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        per_target[tgt] = {"r2": r2, "rmse": rmse, "mae": mae}
    metrics['per_target'] = per_target

    print(f"   Hybrid Model Overall R² (RF + XGB + SVM): {metrics['overall_r2']:.4f}")
    for tgt, m in per_target.items():
        r2_str = f"{m['r2']:.4f}" if not math.isnan(m['r2']) else "nan"
        print(f"    {tgt:<20} R²={r2_str}   RMSE={m['rmse']:.4f}   MAE={m['mae']:.4f}")

    # Predicted avg concentrations (mean of hybrid predictions on test set)
    pred_df = pd.DataFrame(pred_hybrid, columns=targets)
    avg_concentrations = pred_df.mean()

    return avg_concentrations, site_crop_recommendation, metrics, df_clean

# ============================
# RISK FLAG FEATURE ENGINEERING
# ============================
def metal_risk_flags_from_series(metal_series, thresholds):
    """
    Given a pd.Series or dict-like of metal concentrations and thresholds dict,
    return a dict of flags (metal_above_thr) and a count field.
    thresholds: dict like {'Lead_Pb': 50, 'Chromium_Cr': 100, ...} in mg/kg
    """
    flags = {}
    for metal, thr in thresholds.items():
        val = metal_series.get(metal, np.nan) if isinstance(metal_series, dict) else metal_series.get(metal, np.nan)
        flags[f"{metal}_above_thr"] = int((not pd.isna(val)) and (val > thr))
    flags["num_metals_above_thr"] = sum(v for k, v in flags.items() if k.endswith("_above_thr"))
    return flags

# ============================
# CROP CLASSIFIER
# ============================
def train_crop_classifier(csv_path, features, metals, crop_col='Crops_Grown', thresholds=None):
    """
    Trains a RandomForest classifier to predict crop (categorical) using features + metal columns.
    Returns: (clf, label_encoder, model_features, suggest_crops_fn)
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    if crop_col not in df.columns:
        raise ValueError(f"{crop_col} not found in CSV: {csv_path}")


    keep_cols = features + metals + [crop_col]
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for classifier: {missing}")

    df_sub = df[keep_cols].copy()
    # coerce numeric
    for c in features + metals:
        df_sub[c] = pd.to_numeric(df_sub[c], errors='coerce')
    df_sub = df_sub.dropna()
    if len(df_sub) < 10:
        print(f" Warning: Only {len(df_sub)} labeled rows for classifier training — performance may be poor.")

    # Add risk flags if thresholds given
    if thresholds:
        flags = df_sub.apply(lambda r: pd.Series(metal_risk_flags_from_series(r.to_dict(), thresholds)), axis=1)
        df_sub = pd.concat([df_sub.reset_index(drop=True), flags.reset_index(drop=True)], axis=1)
        model_features = features + metals + list(flags.columns)
    else:
        model_features = features + metals

    # Label encode crops
    le = LabelEncoder()
    y = le.fit_transform(df_sub[crop_col].astype(str))

    X = df_sub[model_features]

    # Train/test split (stratify when possible)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    except Exception:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("\n Crop classifier report:")
    try:
        print(classification_report(y_test, preds, target_names=le.classes_))
    except Exception:
        print(" Classification report could not be generated (maybe too many classes or single-sample classes).")
    print(" Accuracy:", accuracy_score(y_test, preds))

    def suggest_crops(sample_dict, top_k=3):
        samp = {k: sample_dict.get(k, np.nan) for k in model_features}
        samp_df = pd.DataFrame([samp])
        samp_df = samp_df.astype(float).fillna(0.0)
        probs = clf.predict_proba(samp_df)[0]
        top_idx = np.argsort(probs)[-top_k:][::-1]
        return [(le.classes_[i], float(probs[i])) for i in top_idx]

    return clf, le, model_features, suggest_crops

# ============================
# SITES configuration
# ============================
SITES = {
    "Gudipudi": {
        "csv": "/content/Gudipudi_Metal_Analysis_CLEANED.csv",
        "features": ['Latitude', 'Longitude', 'Dist_km', 'Iron_Oxide_Index', 'Clay_Ratio', 'GNDVI_Veg', 'LST_Celsius'],
        "targets": ['Lead_Pb', 'Chromium_Cr', 'Iron_Fe', 'Zinc_Zn']
    },
    "Cheruvu": {
        "csv": "/content/Cheruvu_Metal_Analysis_CLEANED.csv",
        "features": ['Latitude', 'Longitude', 'Dist_km', 'Iron_Oxide_Index', 'Clay_Ratio', 'GNDVI_Veg', 'LST_Celsius'],
        "targets": ['Lead_Pb', 'Chromium_Cr', 'Iron_Fe', 'Zinc_Zn']
    },
    "Appikatla": {
        "csv": "/content/Appikatla_Metal_Analysis_CLEANED.csv",
        "features": ['Latitude', 'Longitude', 'Dist_km', 'Iron_Oxide_Index', 'Clay_Ratio', 'GNDVI_Veg', 'LST_Celsius'],
        "targets": ['Chromium_Cr', 'Iron_Fe', 'Zinc_Zn', 'Nickel_Ni']
    }
}

# ============================
# Placeholder metal thresholds (mg/kg)
# ============================
METAL_THRESHOLDS = {
    'Lead_Pb': 50.0,       # example placeholder
    'Chromium_Cr': 100.0,  # example placeholder
    'Iron_Fe': 5000.0,
    'Zinc_Zn': 300.0,
    'Nickel_Ni': 60.0
}

# ============================
# MAIN: per-site analysis + classifier + global accuracy
# ============================
if __name__ == "__main__":
    print("Starting integrated metal -> crop analysis pipeline ...\n")
    final_results = {}
    cleaned_dfs_for_global = []

    # Per-site analyses
    for site, config in SITES.items():
        avg_conc, site_rec, metrics, df_clean = analyze_site_no_dl(site, config, drop_na=True)
        if avg_conc is None:
            print(f" Skipping site {site} due to earlier errors.\n")
            continue

        cleaned_dfs_for_global.append(df_clean.copy())

        # Build sample for crop suggestion using mean features + predicted metals
        sample_features_mean = df_clean[config['features']].mean().to_dict()
        sample_with_metals = sample_features_mean.copy()
        for m in config['targets']:
            sample_with_metals[m] = float(avg_conc.get(m, np.nan))
        flags = metal_risk_flags_from_series(sample_with_metals, METAL_THRESHOLDS)
        sample_with_metals.update(flags)

        # Report predicted concentrations and simple safety summary
        print("\n" + "-"*60)
        print(f" SITE: {site} - Predicted average concentrations (from hybrid RF+XGB+SVM):")
        print("-"*60)
        for metal, val in avg_conc.items():
            percentage = val / 10000.0  # mg/kg -> %
            print(f"  {metal:<15} {val:10.2f} mg/kg   ({percentage:.5f} %)")
        print("-"*60)
        print(f" Simple risk flags (based on thresholds):")
        for k, v in flags.items():
            print(f"   {k}: {v}")
        print(f" Site's original crop column mode (if present): {site_rec}")
        print(f" Hybrid model overall R² (site level): {metrics.get('overall_r2'):.4f}\n")

        # Optional: train crop classifier if label column exists
        csv_path = config['csv']
        crop_col_candidates = ['Crops_Grown', 'Top_Crop', 'Dominant_Crop_By_Metal']
        crop_col_found = None
        df_full = pd.read_csv(csv_path)
        df_full.columns = [c.strip() for c in df_full.columns]
        for c in crop_col_candidates:
            if c in df_full.columns:
                crop_col_found = c
                break

        crop_suggestions = None
        if crop_col_found:
            print(f" Training crop classifier using label column '{crop_col_found}' (weak supervision)...")
            try:
                clf, le, model_features, suggest_fn = train_crop_classifier(
                    csv_path, config['features'], config['targets'],
                    crop_col=crop_col_found, thresholds=METAL_THRESHOLDS
                )
                # prepare sample dict for suggestion
                sample_for_model = {mf: sample_with_metals.get(mf, 0.0) for mf in model_features}
                crop_suggestions = suggest_fn(sample_for_model, top_k=3)
                print(" Top crop suggestions (crop, probability):")
                for c_name, p in crop_suggestions:
                    print(f"   - {c_name}: {p:.3f}")
            except Exception as e:
                print(" Could not train crop classifier:", str(e))
        else:
            print(" No crop label column found in CSV; skipping classifier training.")

        final_results[site] = {
            "avg_concentrations": avg_conc,
            "site_rec_mode": site_rec,
            "metrics": metrics,
            "risk_flags": flags,
            "crop_suggestions": crop_suggestions
        }

    # ============================
    # GLOBAL ACCURACY: combine sites using common features & targets (RF + XGB + SVM)
    # ============================
    if not cleaned_dfs_for_global:
        print("No cleaned data available from any site to compute global accuracy.")
    else:
        # Determine common features/targets from SITES definition
        all_feature_lists = [set(cfg['features']) for cfg in SITES.values() if cfg.get('features')]
        all_target_lists = [set(cfg['targets']) for cfg in SITES.values() if cfg.get('targets')]

        common_feature_set = set.intersection(*all_feature_lists) if len(all_feature_lists) > 0 else set()
        common_target_set = set.intersection(*all_target_lists) if len(all_target_lists) > 0 else set()

        if not common_feature_set:
            print(" Warning: No common feature columns across sites. Cannot build a global model.")
        if not common_target_set:
            print(" Warning: No common target columns across sites. Cannot build a global model.")

        if common_feature_set and common_target_set:
            common_features = sorted(list(common_feature_set))
            common_targets = sorted(list(common_target_set))
            print("\n" + "="*80)
            print("   COMPUTING GLOBAL MODEL ACCURACY (ALL SITES COMBINED, RF+XGB+SVM)")
            print(f"   Common features used: {common_features}")
            print(f"   Common targets used:  {common_targets}")
            print("="*80)

            combined_list = []
            for site, cfg in SITES.items():
                csv_path = cfg['csv']
                if not os.path.exists(csv_path):
                    print(f"  Skipping {site}: CSV not found at {csv_path}")
                    continue
                df_temp = pd.read_csv(csv_path)
                df_temp.columns = [c.strip() for c in df_temp.columns]
                keep_cols = common_features + common_targets
                missing = [c for c in keep_cols if c not in df_temp.columns]
                if missing:
                    print(f"  Skipping {site}: missing columns for global model: {missing}")
                    continue
                df_sub = df_temp[keep_cols].copy()
                for c in keep_cols:
                    df_sub[c] = pd.to_numeric(df_sub[c], errors='coerce')
                before_len = len(df_sub)
                df_sub = df_sub.dropna()
                after_len = len(df_sub)
                if after_len == 0:
                    print(f"  Site {site} contributed 0 rows after dropna (skipping).")
                    continue
                print(f"  Site {site}: contributed {after_len} rows (dropped {before_len-after_len}).")
                combined_list.append(df_sub)

            if not combined_list:
                print("No site contributed valid rows for global model after cleaning. Aborting global accuracy computation.")
            else:
                global_df = pd.concat(combined_list, ignore_index=True)
                print(f"\n Total combined dataset size (global): {len(global_df)} rows")

                Xg = global_df[common_features]
                yg = global_df[common_targets]

                Xg_train, Xg_test, yg_train, yg_test = train_test_split(
                    Xg, yg, test_size=0.2, random_state=42
                )

                # RF global
                rf_global = RandomForestRegressor(n_estimators=100, random_state=42)
                rf_global.fit(Xg_train, yg_train)
                pred_rf_g = rf_global.predict(Xg_test)

                # XGB global
                xgb_global = MultiOutputRegressor(
                    XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbosity=0)
                )
                xgb_global.fit(Xg_train, yg_train)
                pred_xgb_g = xgb_global.predict(Xg_test)

                # SVM global
                svr_global = MultiOutputRegressor(SVR(kernel='rbf', C=100.0, epsilon=0.1, gamma='scale'))
                svr_global.fit(Xg_train, yg_train)
                pred_svr_g = svr_global.predict(Xg_test)

                # Hybrid global prediction
                pred_hybrid_g = (pred_rf_g + pred_xgb_g + pred_svr_g) / 3.0

                try:
                    global_r2 = r2_score(yg_test, pred_hybrid_g)
                except Exception:
                    global_r2 = float('nan')

                print(f"\n GLOBAL HYBRID MODEL ACCURACY (RF+XGB+SVM, R²): {global_r2:.4f}")

                print("\n Per-target R² scores (global):")
                for i, tgt in enumerate(common_targets):
                    y_true = yg_test.iloc[:, i].values
                    y_pred = pred_hybrid_g[:, i]
                    if len(np.unique(y_true)) > 1:
                        r2 = r2_score(y_true, y_pred)
                    else:
                        r2 = float('nan')
                    r2_str = f"{r2:.4f}" if not math.isnan(r2) else "nan"
                    print(f"  {tgt:<15} R² = {r2_str}")
