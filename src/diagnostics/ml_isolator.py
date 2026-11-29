"""Temperature-conditioned Random Forest classifier and SHAP explainer.

Provides an advisory root-cause breakdown across normal operation, 12V wake-up
brownouts, normal cold impedance, early degradation, and severe cell imbalance.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import shap

logger = logging.getLogger(__name__)


DIAGNOSTIC_CLASSES = [
    "HEALTHY_NOMINAL",
    "COLD_WEATHER_12V_BMS_WAKEUP_DROP",
    "NORMAL_COLD_WEATHER_PHYSICS",
    "HIGH_VOLTAGE_BATTERY_PACK_DEGRADATION",
    "HIGH_VOLTAGE_BATTERY_PACK_FAILURE",
]

CLASS_HUMAN_NAMES = {
    "HEALTHY_NOMINAL": "Normal Operating Condition (All Systems Healthy)",
    "COLD_WEATHER_12V_BMS_WAKEUP_DROP": "Cold-Weather 12V BMS Wake-Up Drop & Normal Cold HV Impedance",
    "NORMAL_COLD_WEATHER_PHYSICS": "Normal Cold-Weather High-Voltage Battery Impedance",
    "HIGH_VOLTAGE_BATTERY_PACK_DEGRADATION": "High-Voltage Battery Pack Early Degradation / Minor Imbalance",
    "HIGH_VOLTAGE_BATTERY_PACK_FAILURE": "High-Voltage Battery Pack Cell Group Failure / Severe Imbalance",
}


class MLFaultIsolator:
    """Temperature-conditioned ML diagnostic classifier with SHAP explanations."""

    # Number of simulated drives used for training (tests lower this for speed).
    TRAINING_DRIVES = 1200

    FEATURE_NAMES = [
        "min_12v_startup_v",
        "min_12v_drive_v",
        "max_cell_delta_mv",
        "avg_cell_delta_mv",
        "median_cell_delta_mv",
        "start_pack_temp_c",
        "temp_recovery_delta_c",
        "mean_ambient_temp_c",
        "max_resistance_mohm",
        "warm_resistance_mohm",
        "cold_impedance_ratio",
    ]

    def __init__(self, model_dir: Optional[str | Path] = None, force_retrain: bool = False):
        self.class_names = [
            "Normal Operating Condition (All Systems Healthy)",
            "Cold-Weather 12V BMS Wake-Up Drop & Normal Cold HV Impedance",
            "Normal Cold-Weather High-Voltage Battery Impedance",
            "High-Voltage Battery Pack Early Degradation / Minor Imbalance",
            "High-Voltage Battery Pack Cell Group Failure / Severe Imbalance",
        ]
        if model_dir is None:
            model_dir = Path(__file__).resolve().parent.parent.parent / "data" / "models"
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        # v2: trained on simulated drives labelled by the deterministic rules.
        self.model_path = self.model_dir / "rf_fault_isolator_v2.joblib"
        self.classifier: Optional[RandomForestClassifier] = None
        self.explainer: Optional[shap.TreeExplainer] = None
        self._ensure_trained_model(force_retrain=force_retrain)

    def extract_features(self, df: pd.DataFrame) -> Dict[str, float]:
        """Extract advisory-model features, with finite defaults for missing inputs.

        Defaults are model imputations, never measured telemetry or rule evidence.
        Work on a copy so they cannot leak into the deterministic evaluator.
        """
        df = df.copy()
        for column in (
            "timestamp_s", "v_12v_battery", "hv_cell_delta_mv",
            "hv_pack_temp_c", "ambient_temp_c", "hv_internal_resistance_mohm",
        ):
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        v_12v = df["v_12v_battery"].dropna() if "v_12v_battery" in df.columns else pd.Series([12.6])
        t_col = df["timestamp_s"] if "timestamp_s" in df.columns else pd.Series(np.arange(len(df)) * 0.25, index=df.index)

        # First 15 s captures the key-on boot window before DC-DC charging takes over
        if "v_12v_battery" in df.columns and not v_12v.empty:
            startup_12v = df.loc[t_col <= 15.0, "v_12v_battery"].dropna()
            min_12v_startup = float(startup_12v.min()) if not startup_12v.empty else float(v_12v.min())
            min_12v_drive = float(v_12v.min())
        else:
            min_12v_startup = 12.6
            min_12v_drive = 12.6

        cell_delta = df["hv_cell_delta_mv"].dropna() if "hv_cell_delta_mv" in df.columns else pd.Series([12.0])
        max_cell_delta = float(cell_delta.max()) if not cell_delta.empty else 12.0
        avg_cell_delta = float(cell_delta.mean()) if not cell_delta.empty else 12.0
        median_cell_delta = float(cell_delta.median()) if not cell_delta.empty else 12.0

        pack_t = df["hv_pack_temp_c"].dropna() if "hv_pack_temp_c" in df.columns else pd.Series([20.0])
        start_t = float(pack_t.iloc[0]) if not pack_t.empty else 20.0
        final_t = float(pack_t.iloc[-1]) if not pack_t.empty else 20.0
        temp_recovery = final_t - start_t
        
        amb_t_s = df["ambient_temp_c"].dropna() if "ambient_temp_c" in df.columns else pd.Series([20.0])
        amb_t = float(amb_t_s.mean()) if not amb_t_s.empty else 20.0

        res = df["hv_internal_resistance_mohm"].dropna() if "hv_internal_resistance_mohm" in df.columns else pd.Series([120.0])
        max_res = float(res.max()) if not res.empty else 120.0
        fallback_warm_res = float(res.iloc[-1]) if not res.empty else 120.0

        # Use >=10 C (or second half of drive) to check whether cold impedance resolved
        if "hv_pack_temp_c" in df.columns:
            warm_mask = (df["hv_pack_temp_c"] >= 10.0) | (t_col >= (t_col.max() * 0.5))
            warm_res_series = df.loc[warm_mask, "hv_internal_resistance_mohm"].dropna() if "hv_internal_resistance_mohm" in df.columns else pd.Series()
            warm_res = float(warm_res_series.median()) if not warm_res_series.empty else fallback_warm_res
        else:
            warm_res = fallback_warm_res

        # Ratio of observed peak resistance against expected cold-scaled baseline (~115 mOhm at 15C)
        expected_mohm_at_start = 115.0 * (1.0 + max(0.0, 15.0 - start_t) * 0.08)
        cold_ratio = max_res / max(1.0, expected_mohm_at_start)

        return {
            "min_12v_startup_v": round(min_12v_startup, 3),
            "min_12v_drive_v": round(min_12v_drive, 3),
            "max_cell_delta_mv": round(max_cell_delta, 2),
            "avg_cell_delta_mv": round(avg_cell_delta, 2),
            "median_cell_delta_mv": round(median_cell_delta, 2),
            "start_pack_temp_c": round(start_t, 2),
            "temp_recovery_delta_c": round(temp_recovery, 2),
            "mean_ambient_temp_c": round(amb_t, 2),
            "max_resistance_mohm": round(max_res, 1),
            "warm_resistance_mohm": round(warm_res, 1),
            "cold_impedance_ratio": round(cold_ratio, 2),
        }

    def identify_imputed_inputs(self, df: pd.DataFrame) -> List[str]:
        """Identify raw sensor columns whose values had to be imputed for the advisory model."""
        imputed = []
        sensor_cols = [
            "v_12v_battery",
            "hv_cell_delta_mv",
            "hv_pack_temp_c",
            "ambient_temp_c",
            "hv_internal_resistance_mohm",
        ]
        for col in sensor_cols:
            if col not in df.columns:
                imputed.append(col)
            else:
                series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                if series.empty:
                    imputed.append(col)
        return imputed

    def _generate_synthetic_training_data(self, n_samples: int = 3000) -> Tuple[np.ndarray, np.ndarray]:
        """Synthesizes domain-calibrated automotive training distributions."""
        np.random.seed(42)
        X = []
        y = []

        for _ in range(n_samples):
            scenario = np.random.choice([0, 1, 2, 3, 4], p=[0.20, 0.25, 0.15, 0.20, 0.20])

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
                v_12v_start = np.random.uniform(10.5, 11.45)
                v_12v_drive = np.random.uniform(13.8, 14.6)
                max_delta = np.random.uniform(9.0, 28.0)
                avg_delta = max_delta * np.random.uniform(0.5, 0.8)
                max_res = np.random.uniform(240.0, 420.0)
                warm_res = np.random.uniform(115.0, 165.0)
                cold_ratio = np.random.uniform(0.85, 1.3)

            elif scenario == 2:  # NORMAL_COLD_WEATHER_PHYSICS
                start_t = np.random.uniform(-18.0, 0.0)
                amb_t = start_t + np.random.uniform(-3.0, 1.0)
                temp_rec = np.random.uniform(12.0, 24.0)
                v_12v_start = np.random.uniform(11.6, 12.4)
                v_12v_drive = np.random.uniform(14.0, 14.5)
                max_delta = np.random.uniform(10.0, 28.0)
                avg_delta = max_delta * np.random.uniform(0.5, 0.8)
                max_res = np.random.uniform(280.0, 440.0)
                warm_res = np.random.uniform(115.0, 165.0)
                cold_ratio = np.random.uniform(0.9, 1.3)

            elif scenario == 3:  # Early degradation / minor imbalance
                start_t = np.random.uniform(5.0, 35.0)
                amb_t = start_t + np.random.uniform(-3.0, 3.0)
                temp_rec = np.random.uniform(2.0, 12.0)
                v_12v_start = np.random.uniform(11.8, 12.6)
                v_12v_drive = np.random.uniform(13.9, 14.5)
                max_delta = np.random.uniform(62.0, 180.0)
                avg_delta = np.random.uniform(25.0, 60.0)
                max_res = np.random.uniform(130.0, 220.0)
                warm_res = max_res * np.random.uniform(0.88, 1.02)
                cold_ratio = np.random.uniform(0.9, 1.4)

            else:  # Severe cell imbalance
                start_t = np.random.uniform(-10.0, 35.0)
                amb_t = start_t + np.random.uniform(-2.0, 2.0)
                temp_rec = np.random.uniform(2.0, 15.0)
                v_12v_start = np.random.uniform(11.6, 12.6)
                v_12v_drive = np.random.uniform(13.9, 14.5)
                avg_delta = np.random.uniform(105.0, 450.0)
                max_delta = avg_delta * np.random.uniform(1.15, 2.2)
                max_res = np.random.uniform(140.0, 350.0)
                warm_res = max_res * np.random.uniform(0.85, 1.05)
                cold_ratio = np.random.uniform(0.9, 2.0)

            feat_vec = [
                v_12v_start, v_12v_drive, max_delta, avg_delta,
                start_t, temp_rec, amb_t, max_res, warm_res, cold_ratio
            ]
            X.append(feat_vec)
            y.append(scenario)

        return np.array(X), np.array(y)

    def _generate_simulated_training_data(self, n_drives: int = 1200, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate full drives and label each with the deterministic rule verdict.

        Training on rule-labelled simulations keeps the advisory model aligned
        with the red/yellow policy (sustained severe vs. probable minor), and
        includes accel/regen spike drives that must stay healthy.
        """
        import warnings
        from src.simulation.drive_generator import DriveGenerator
        from src.simulation.fault_injector import FaultInjector
        from src.ingestion.time_aligner import TimeGridAligner
        from src.ingestion.feature_builder import PhysicsFeatureBuilder
        from src.diagnostics.rule_evaluator import RuleEvaluator

        rng = np.random.default_rng(seed)
        np.random.seed(seed)
        gen, inj = DriveGenerator(), FaultInjector()
        aligner, builder, rules = TimeGridAligner(), PhysicsFeatureBuilder(), RuleEvaluator()
        X, y = [], []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(n_drives):
                kind = rng.choice(["healthy", "cold", "12v", "cold_12v", "minor", "severe", "mild"],
                                  p=[0.16, 0.12, 0.12, 0.10, 0.22, 0.18, 0.10])
                ambient = float(rng.uniform(-18.0, 2.0) if "cold" in kind else rng.uniform(5.0, 35.0))
                drive = gen.generate_drive(duration_minutes=float(rng.uniform(4.0, 12.0)),
                                           ambient_temp_c=ambient,
                                           initial_12v_battery_v=float(rng.uniform(11.9, 12.7)))
                if kind == "12v":
                    drive, _ = inj.inject_12v_wakeup_brownout(drive, dip_voltage_v=float(rng.uniform(10.2, 11.45)))
                elif kind == "cold_12v":
                    drive, _ = inj.inject_combined_cold_and_12v(drive, ambient_c=ambient,
                                                                 dip_voltage_v=float(rng.uniform(10.2, 11.45)))
                elif kind == "minor":
                    drive, _ = inj.inject_cell_imbalance_failure(drive, float(rng.uniform(0.0006, 0.0022)),
                                                                 float(rng.uniform(25.0, 50.0)))
                elif kind == "severe":
                    drive, _ = inj.inject_cell_imbalance_failure(drive, float(rng.uniform(0.0015, 0.003)),
                                                                 float(rng.uniform(55.0, 130.0)))
                elif kind == "mild":  # borderline / spike-only cells that should stay healthy
                    drive, _ = inj.inject_cell_imbalance_failure(drive, float(rng.uniform(0.0, 0.0008)),
                                                                 float(rng.uniform(0.0, 20.0)))
                df = builder.compute_features(aligner.align(drive))
                verdict = rules.evaluate(df)
                hv = verdict["hv_battery_pack"]["status"]
                v12 = verdict["v_12v_system"]["status"]
                feats = self.extract_features(df)
                if hv == "CRITICAL_CELL_FAILURE":
                    label = 4
                elif hv == "EARLY_DEGRADATION":
                    label = 3
                elif hv == "INSUFFICIENT_DATA":
                    continue
                elif v12 in ("DEGRADED_WAKEUP_DIP", "CRITICAL_BROWNOUT"):
                    label = 1
                elif hv == "HEALTHY_COLD_RECOVERED" or feats["start_pack_temp_c"] <= 2.0:
                    label = 2
                else:
                    label = 0
                X.append([feats[k] for k in self.FEATURE_NAMES])
                y.append(label)
        return np.array(X), np.array(y)

    def _ensure_trained_model(self, force_retrain: bool = False) -> None:
        """Loads pre-trained model weights from data/models/ or trains and caches a new model."""
        if not force_retrain and self.model_path.exists():
            try:
                clf = joblib.load(self.model_path)
                if len(clf.classes_) == len(DIAGNOSTIC_CLASSES):
                    self.classifier = clf
                    self.explainer = shap.TreeExplainer(clf)
                    logger.info("Loaded pre-trained ML Fault Isolator model from %s", self.model_path)
                    return
                else:
                    logger.info("Cached model has %d classes, expected %d. Retraining...", len(clf.classes_), len(DIAGNOSTIC_CLASSES))
            except Exception as e:
                logger.warning("Could not load cached model from %s (%s). Retraining...", self.model_path, e)

        logger.info("Training Random Forest on rule-labelled simulated drives (5 diagnostic classes)...")
        X_train, y_train = self._generate_simulated_training_data(n_drives=self.TRAINING_DRIVES)
        
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=2,
            random_state=42,
        )
        clf.fit(X_train, y_train)
        self.classifier = clf
        self.explainer = shap.TreeExplainer(clf)

        try:
            joblib.dump(clf, self.model_path)
            logger.info("Saved trained ML model weights to %s", self.model_path)
        except Exception as e:
            logger.warning("Failed to save model weights to %s: %s", self.model_path, e)

        logger.info("ML Fault Isolator model and SHAP explainer initialized successfully.")

    def predict(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs temperature-conditioned inference with probability breakdown and SHAP feature attribution."""
        if self.classifier is None or self.explainer is None:
            self._ensure_trained_model()

        feat_dict = self.extract_features(df)
        feat_vec = np.array([[feat_dict[k] for k in self.FEATURE_NAMES]])

        probs = self.classifier.predict_proba(feat_vec)[0]
        top_idx = int(np.argmax(probs))
        top_prob = float(probs[top_idx])
        top_class = DIAGNOSTIC_CLASSES[top_idx]
        top_label = CLASS_HUMAN_NAMES[top_class]

        prob_distribution = {
            CLASS_HUMAN_NAMES[cls]: round(float(probs[i]) * 100.0, 1)
            for i, cls in enumerate(DIAGNOSTIC_CLASSES)
        }

        shap_values = self.explainer.shap_values(feat_vec)
        # TreeExplainer returns a list of arrays or a 3D ndarray depending on SHAP version
        if isinstance(shap_values, list):
            class_shap = shap_values[top_idx][0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            class_shap = shap_values[0, :, top_idx]
        else:
            class_shap = np.array(shap_values)[0]

        shap_explanations = []
        for feat_name, impact in zip(self.FEATURE_NAMES, class_shap):
            raw_val = feat_dict[feat_name]
            shap_explanations.append({
                "feature": feat_name,
                "value": raw_val,
                "impact": round(float(impact), 4),
                "direction": "supports" if impact > 0 else "contradicts",
            })

        shap_explanations.sort(key=lambda x: abs(x["impact"]), reverse=True)
        imputed_columns = self.identify_imputed_inputs(df)

        return {
            "predicted_class": top_class,
            "diagnosis_label": top_label,
            "confidence_pct": round(top_prob * 100.0, 1),
            "advisory_only": True,
            "classification_basis": "advisory_ml",
            "confidence_interpretation": "uncalibrated_model_score",
            "imputed_input_columns": imputed_columns,
            "probability_breakdown": prob_distribution,
            "extracted_features": feat_dict,
            "shap_attribution": shap_explanations[:6],
        }
