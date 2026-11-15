"""Temperature-Conditioned ML Fault Isolator & SHAP Explainer (Stage 6 Diagnostics).

Separates harmless cold-weather physics and weak 12V accessory batteries
from expensive high-voltage battery pack failures using temperature-conditioned
feature representations and Tree-based ensemble classifiers with SHAP attribution.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import shap

logger = logging.getLogger(__name__)


# Root-cause diagnostic classes
DIAGNOSTIC_CLASSES = [
    "HEALTHY_NOMINAL",
    "COLD_WEATHER_12V_BMS_WAKEUP_DROP",
    "NORMAL_COLD_WEATHER_PHYSICS",
    "HIGH_VOLTAGE_BATTERY_PACK_FAILURE",
]

CLASS_HUMAN_NAMES = {
    "HEALTHY_NOMINAL": "Normal Operating Condition (All Systems Healthy)",
    "COLD_WEATHER_12V_BMS_WAKEUP_DROP": "Cold-Weather 12V BMS Wake-Up Drop & Normal Cold HV Impedance",
    "NORMAL_COLD_WEATHER_PHYSICS": "Normal Cold-Weather High-Voltage Battery Impedance",
    "HIGH_VOLTAGE_BATTERY_PACK_FAILURE": "High-Voltage Battery Pack Cell Group Failure / Severe Imbalance",
}


class MLFaultIsolator:
    """Temperature-conditioned ML diagnostic classifier with SHAP explanations."""

    FEATURE_NAMES = [
        "min_12v_startup_v",
        "min_12v_drive_v",
        "max_cell_delta_mv",
        "avg_cell_delta_mv",
        "start_pack_temp_c",
        "temp_recovery_delta_c",
        "mean_ambient_temp_c",
        "max_resistance_mohm",
        "warm_resistance_mohm",
        "cold_impedance_ratio",
    ]

    def __init__(self, model_dir: Optional[str | Path] = None):
        if model_dir is None:
            model_dir = Path(__file__).resolve().parent.parent.parent / "data" / "models"
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.classifier: Optional[RandomForestClassifier] = None
        self.explainer: Optional[shap.TreeExplainer] = None
        self._ensure_trained_model()

    def extract_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Extracts high-order diagnostic features from a processed drive time-series."""
        # 1. 12V battery features
        v_12v = df["v_12v_battery"].dropna() if "v_12v_battery" in df.columns else pd.Series([12.6])
        t_col = df["timestamp_s"] if "timestamp_s" in df.columns else pd.Series(np.arange(len(df)) * 0.25, index=df.index)
        
        # 12V startup dip in first 15 seconds
        if "v_12v_battery" in df.columns:
            startup_12v = df.loc[t_col <= 15.0, "v_12v_battery"].dropna()
            min_12v_startup = float(startup_12v.min()) if not startup_12v.empty else float(v_12v.min())
            min_12v_drive = float(v_12v.min())
        else:
            min_12v_startup = 12.6
            min_12v_drive = 12.6

        # 2. HV Cell Delta features
        cell_delta = df["hv_cell_delta_mv"].dropna() if "hv_cell_delta_mv" in df.columns else pd.Series([12.0])
        max_cell_delta = float(cell_delta.max()) if not cell_delta.empty else 12.0
        avg_cell_delta = float(cell_delta.mean()) if not cell_delta.empty else 12.0

        # 3. Thermal features
        pack_t = df["hv_pack_temp_c"].dropna() if "hv_pack_temp_c" in df.columns else pd.Series([20.0])
        start_t = float(pack_t.iloc[0]) if not pack_t.empty else 20.0
        final_t = float(pack_t.iloc[-1]) if not pack_t.empty else 20.0
        temp_recovery = final_t - start_t
        
        amb_t_s = df["ambient_temp_c"].dropna() if "ambient_temp_c" in df.columns else pd.Series([20.0])
        amb_t = float(amb_t_s.mean()) if not amb_t_s.empty else 20.0

        # 4. Resistance features
        res = df["hv_internal_resistance_mohm"].dropna() if "hv_internal_resistance_mohm" in df.columns else pd.Series([120.0])
        max_res = float(res.max()) if not res.empty else 120.0
        
        # Warm resistance (when pack is >= 10 deg C or in latter half of drive)
        if "hv_pack_temp_c" in df.columns:
            warm_mask = (df["hv_pack_temp_c"] >= 10.0) | (t_col >= (t_col.max() * 0.5))
            warm_res_series = df.loc[warm_mask, "hv_internal_resistance_mohm"].dropna() if "hv_internal_resistance_mohm" in df.columns else pd.Series()
            warm_res = float(warm_res_series.median()) if not warm_res_series.empty else float(res.iloc[-1])
        else:
            warm_res = float(res.iloc[-1])

        # Temperature-conditioned impedance ratio
        expected_mohm_at_start = 115.0 * (1.0 + max(0.0, 15.0 - start_t) * 0.08)
        cold_ratio = max_res / max(1.0, expected_mohm_at_start)

        return {
            "min_12v_startup_v": round(min_12v_startup, 3),
            "min_12v_drive_v": round(min_12v_drive, 3),
            "max_cell_delta_mv": round(max_cell_delta, 2),
            "avg_cell_delta_mv": round(avg_cell_delta, 2),
            "start_pack_temp_c": round(start_t, 2),
            "temp_recovery_delta_c": round(temp_recovery, 2),
            "mean_ambient_temp_c": round(amb_t, 2),
            "max_resistance_mohm": round(max_res, 1),
            "warm_resistance_mohm": round(warm_res, 1),
            "cold_impedance_ratio": round(cold_ratio, 2),
        }

    def _generate_synthetic_training_data(self, n_samples: int = 3000) -> Tuple[np.ndarray, np.ndarray]:
        """Synthesizes domain-calibrated automotive training distributions."""
        np.random.seed(42)
        X = []
        y = []

        for _ in range(n_samples):
            scenario = np.random.choice([0, 1, 2, 3], p=[0.25, 0.35, 0.20, 0.20])

            if scenario == 0:  # HEALTHY_NOMINAL
                start_t = np.random.uniform(10.0, 32.0)
                amb_t = start_t + np.random.uniform(-3.0, 3.0)
                temp_rec = np.random.uniform(2.0, 8.0)
                v_12v_start = np.random.uniform(11.8, 12.6)
                v_12v_drive = np.random.uniform(13.8, 14.5)
                max_delta = np.random.uniform(8.0, 24.0)
                avg_delta = max_delta * np.random.uniform(0.5, 0.8)
                max_res = np.random.uniform(110.0, 160.0)
                warm_res = max_res * np.random.uniform(0.85, 1.0)
                cold_ratio = np.random.uniform(0.8, 1.2)

            elif scenario == 1:  # COLD_WEATHER_12V_BMS_WAKEUP_DROP
                start_t = np.random.uniform(-15.0, 2.0)
                amb_t = start_t + np.random.uniform(-4.0, 1.0)
                temp_rec = np.random.uniform(10.0, 22.0)
                v_12v_start = np.random.uniform(10.5, 11.45)  # Brownout dip below 11.5V
                v_12v_drive = np.random.uniform(13.8, 14.6)
                max_delta = np.random.uniform(9.0, 28.0)  # HV cells completely healthy!
                avg_delta = max_delta * np.random.uniform(0.5, 0.8)
                max_res = np.random.uniform(240.0, 420.0)  # High when cold
                warm_res = np.random.uniform(115.0, 165.0)  # Self-resolves when warm
                cold_ratio = np.random.uniform(0.85, 1.3)

            elif scenario == 2:  # NORMAL_COLD_WEATHER_PHYSICS
                start_t = np.random.uniform(-18.0, 0.0)
                amb_t = start_t + np.random.uniform(-3.0, 1.0)
                temp_rec = np.random.uniform(12.0, 24.0)
                v_12v_start = np.random.uniform(11.6, 12.4)  # 12V holds above 11.5V floor
                v_12v_drive = np.random.uniform(14.0, 14.5)
                max_delta = np.random.uniform(10.0, 28.0)  # Healthy cell spread
                avg_delta = max_delta * np.random.uniform(0.5, 0.8)
                max_res = np.random.uniform(280.0, 440.0)
                warm_res = np.random.uniform(115.0, 165.0)
                cold_ratio = np.random.uniform(0.9, 1.3)

            else:  # HIGH_VOLTAGE_BATTERY_PACK_FAILURE
                start_t = np.random.uniform(-10.0, 35.0)
                amb_t = start_t + np.random.uniform(-2.0, 2.0)
                temp_rec = np.random.uniform(2.0, 15.0)
                v_12v_start = np.random.uniform(11.6, 12.6)
                v_12v_drive = np.random.uniform(13.9, 14.5)
                # Severe cell imbalance: from 60 mV up to 800 mV
                max_delta = np.random.uniform(62.0, 800.0)
                avg_delta = max_delta * np.random.uniform(0.45, 0.85)
                # Pack resistance can be nearly normal or mildly elevated
                max_res = np.random.uniform(115.0, 320.0)
                warm_res = max_res * np.random.uniform(0.85, 1.05)
                cold_ratio = np.random.uniform(0.9, 2.0)

            feat_vec = [
                v_12v_start, v_12v_drive, max_delta, avg_delta,
                start_t, temp_rec, amb_t, max_res, warm_res, cold_ratio
            ]
            X.append(feat_vec)
            y.append(scenario)

        return np.array(X), np.array(y)

    def _ensure_trained_model(self) -> None:
        """Trains and validates the Random Forest classifier and SHAP explainer."""
        X_train, y_train = self._generate_synthetic_training_data()
        
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=2,
            random_state=42,
        )
        clf.fit(X_train, y_train)
        self.classifier = clf
        self.explainer = shap.TreeExplainer(clf)
        logger.info("ML Fault Isolator model and SHAP explainer initialized successfully.")

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs temperature-conditioned inference with probability breakdown and SHAP feature attribution."""
        if self.classifier is None or self.explainer is None:
            self._ensure_trained_model()

        feat_dict = self.extract_features(df)
        feat_vec = np.array([[feat_dict[k] for k in self.FEATURE_NAMES]])

        # Predict probabilities
        probs = self.classifier.predict_proba(feat_vec)[0]
        top_idx = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        top_class = DIAGNOSTIC_CLASSES[top_idx]
        top_label = CLASS_HUMAN_NAMES[top_class]

        # Probability distribution dict
        prob_distribution = {
            CLASS_HUMAN_NAMES[cls]: round(float(probs[i]) * 100.0, 1)
            for i, cls in enumerate(DIAGNOSTIC_CLASSES)
        }

        # Calculate SHAP values for the predicted class
        shap_values = self.explainer.shap_values(feat_vec)
        # Handle SHAP multi-class format differences
        if isinstance(shap_values, list):
            class_shap = shap_values[top_idx][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            class_shap = shap_values[0, :, top_idx]
        else:
            class_shap = np.array(shap_values)[0]

        # Sort feature impacts by magnitude
        shap_explanations = []
        for feat_name, impact in zip(self.FEATURE_NAMES, class_shap):
            raw_val = feat_dict[feat_name]
            shap_explanations.append({
                "feature": feat_name,
                "value": raw_val,
                "impact": round(float(impact), 4),
                "direction": "supports" if impact > 0 else "contradicts",
            })
        
        # Sort by absolute SHAP impact descending
        shap_explanations.sort(key=lambda x: abs(x["impact"]), reverse=True)

        return {
            "predicted_class": top_class,
            "diagnosis_label": top_label,
            "confidence_pct": round(top_prob * 100.0, 1),
            "probability_breakdown": prob_distribution,
            "extracted_features": feat_dict,
            "shap_attribution": shap_explanations[:6],  # Top 6 drivers
        }
