from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import BaseEstimator
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "unsw_nb15_model.joblib"
MAX_UPLOAD_ROWS = 2_000


class PCAReconstructionDetector(BaseEstimator):
    def __init__(self, n_components: int = 64, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> PCAReconstructionDetector:
        values = np.asarray(X, dtype=np.float32)
        self.fit_batches(
            values[start : start + 50_000]
            for start in range(0, len(values), 50_000)
        )
        return self

    def fit_batches(self, batches: Any) -> PCAReconstructionDetector:
        self.pca_ = IncrementalPCA(n_components=self.n_components)
        for batch in batches:
            values = np.asarray(batch, dtype=np.float32)
            if len(values) < self.n_components:
                continue
            self.pca_.partial_fit(values)
        if not hasattr(self.pca_, "components_"):
            raise ValueError("PCA training data is too small for the requested components.")
        self.n_features_in_ = self.pca_.n_features_in_
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=np.float32)
        reconstructed = self.pca_.inverse_transform(self.pca_.transform(values))
        return np.mean(np.square(values - reconstructed), axis=1)


@st.cache_resource
def load_model_bundle(path: str, modified_at: float, file_size: int) -> dict[str, Any]:
    return joblib.load(path)


def validate_flows(
    uploaded: pd.DataFrame, bundle: dict[str, Any]
) -> tuple[pd.DataFrame, list[str], list[str]]:
    feature_columns: list[str] = bundle["feature_columns"]
    missing_columns = [column for column in feature_columns if column not in uploaded]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {', '.join(missing_columns)}")
    if len(uploaded) == 0:
        raise ValueError("The uploaded CSV has no flow rows.")
    if len(uploaded) > MAX_UPLOAD_ROWS:
        raise ValueError(
            f"The CSV contains {len(uploaded):,} rows; upload at most "
            f"{MAX_UPLOAD_ROWS:,} rows at a time."
        )

    flows = uploaded.loc[:, feature_columns].copy()
    warnings: list[str] = []
    errors: list[str] = []
    extra_columns = [column for column in uploaded if column not in feature_columns]
    if extra_columns:
        warnings.append(
            f"Ignored {len(extra_columns)} extra column(s), including any labels or IDs."
        )

    numeric_features: list[str] = bundle["numeric_features"]
    for column in numeric_features:
        raw = flows[column].replace(r"^\s*$", np.nan, regex=True)
        converted = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & converted.isna()
        if invalid.any():
            errors.append(
                f"{column}: {int(invalid.sum())} value(s) are not numeric."
            )
        non_finite = converted.notna() & ~np.isfinite(converted)
        if non_finite.any():
            errors.append(
                f"{column}: {int(non_finite.sum())} value(s) are not finite numbers."
            )
        negative = converted < 0
        if negative.any():
            errors.append(
                f"{column}: {int(negative.sum())} value(s) are below the valid minimum of 0."
            )
        bounds = bundle["observed_ranges"].get(column)
        if bounds is not None:
            outside = converted.notna() & (
                (converted < bounds[0]) | (converted > bounds[1])
            )
            if outside.any():
                warnings.append(
                    f"{column}: {int(outside.sum())} value(s) fall outside the "
                    "training range; they are retained for scoring."
                )
        flows[column] = converted

    category_levels: dict[str, list[str]] = bundle["category_levels"]
    for column in bundle["categorical_features"]:
        raw = flows[column].replace(r"^\s*$", np.nan, regex=True)
        normalized = raw.astype("object")
        missing_mask = pd.isna(normalized)
        known = set(category_levels[column])
        unknown = sorted(
            {
                str(value)
                for value in normalized[~missing_mask].unique()
                if str(value) not in known
            }
        )
        if unknown:
            preview = ", ".join(unknown[:5])
            suffix = " ..." if len(unknown) > 5 else ""
            warnings.append(
                f"{column}: unknown category value(s) {preview}{suffix}; "
                "the encoder will ignore them."
            )
        flows[column] = normalized

    missing_cells = int(flows.isna().sum().sum())
    if missing_cells:
        warnings.append(
            f"{missing_cells:,} missing feature value(s) will be imputed by the "
            "saved training-only preprocessing pipeline."
        )
    if errors:
        raise ValueError("\n".join(errors))
    return flows, warnings, extra_columns


def detector_anomaly_scores(detector: Any, transformed: np.ndarray) -> np.ndarray:
    anomaly_score = getattr(detector, "anomaly_score", None)
    if callable(anomaly_score):
        return anomaly_score(transformed)
    if isinstance(detector, IsolationForest):
        return -detector.score_samples(transformed)
    if isinstance(detector, (LocalOutlierFactor, OneClassSVM)):
        return -detector.decision_function(transformed)
    raise TypeError(f"Unsupported anomaly detector: {type(detector).__name__}")


def anomaly_scores(pipeline: Any, flows: pd.DataFrame) -> np.ndarray:
    scores = np.empty(len(flows), dtype=np.float64)
    preprocessor = pipeline.named_steps["preprocess"]
    detector = pipeline.named_steps["classifier"]
    for start in range(0, len(flows), 50_000):
        end = min(start + 50_000, len(flows))
        transformed = preprocessor.transform(flows.iloc[start:end])
        scores[start:end] = detector_anomaly_scores(detector, transformed)
        del transformed
    return scores


def supervised_probabilities(pipeline: Any, flows: pd.DataFrame) -> np.ndarray:
    probabilities = np.empty(len(flows), dtype=np.float64)
    preprocessor = pipeline.named_steps["preprocess"]
    classifier = pipeline.named_steps["classifier"]
    for start in range(0, len(flows), 50_000):
        end = min(start + 50_000, len(flows))
        transformed = preprocessor.transform(flows.iloc[start:end])
        probabilities[start:end] = classifier.predict_proba(transformed)[:, 1]
        del transformed
    return probabilities


def local_ablation(
    pipeline: Any,
    flow: pd.DataFrame,
    prototype: dict[str, Any],
    feature_columns: list[str],
) -> pd.DataFrame:
    original_score = float(anomaly_scores(pipeline, flow)[0])
    explanations: list[dict[str, Any]] = []
    for column in feature_columns:
        altered = flow.copy()
        altered.loc[:, column] = prototype[column]
        replacement_score = float(anomaly_scores(pipeline, altered)[0])
        explanations.append(
            {
                "Feature": column,
                "Input value": flow.iloc[0][column],
                "Benign prototype": prototype[column],
                "Score decrease if replaced": original_score - replacement_score,
            }
        )
    result = pd.DataFrame(explanations)
    result["Absolute contribution"] = result["Score decrease if replaced"].abs()
    return result.sort_values("Absolute contribution", ascending=False)


if __name__ == "__main__":
    st.set_page_config(page_title="Unknown Network Anomaly Explorer", layout="wide")
    st.title("Unknown Network Anomaly Explorer")
    st.caption(
        "Learns typical benign UNSW-NB15 flow patterns and flags deviations for analyst "
        "review. An anomaly score is not proof of an attack."
    )

    if not MODEL_PATH.is_file():
        st.error(
            f"Model bundle not found at `{MODEL_PATH}`. Run every cell in "
            "`unknown_network_anomaly_explorer.ipynb` first."
        )
        st.stop()

    try:
        bundle_stat = MODEL_PATH.stat()
        bundle = load_model_bundle(
            str(MODEL_PATH), bundle_stat.st_mtime, bundle_stat.st_size
        )
    except Exception as exc:
        st.error(
            f"Could not load the model bundle: {type(exc).__name__}: {exc}. "
            "Rerun `unknown_network_anomaly_explorer.ipynb` to regenerate a version 2 bundle."
        )
        st.stop()
    if bundle.get("bundle_version") != 2:
        st.error(
            "This model bundle is missing or has an unsupported version. "
            "Rerun `unknown_network_anomaly_explorer.ipynb` from the first cell "
            "through the final audit to create the required version 2 hybrid bundle."
        )
        st.stop()
    required_keys = {
        "anomaly_pipeline",
        "supervised_pipeline",
        "anomaly_model_name",
        "supervised_model_name",
        "selected_rule",
        "supervised_threshold",
        "anomaly_threshold",
        "feature_columns",
        "numeric_features",
        "categorical_features",
        "category_levels",
        "observed_ranges",
        "normal_prototype",
        "global_importance",
    }
    missing_keys = sorted(required_keys.difference(bundle))
    if missing_keys:
        st.error(
            "The model bundle is incomplete. Missing keys: "
            f"{', '.join(missing_keys)}. Rerun the notebook to regenerate it."
        )
        st.stop()
    anomaly_pipeline = bundle["anomaly_pipeline"]
    supervised_pipeline = bundle["supervised_pipeline"]
    feature_columns = bundle["feature_columns"]
    st.info(
        f"Supervised model: {bundle['supervised_model_name']} | "
        f"Anomaly model: {bundle['anomaly_model_name']} | "
        f"Selected rule: {bundle['selected_rule']} | "
        f"Supervised threshold: {bundle['supervised_threshold']:.3f} | "
        f"Anomaly threshold: {bundle['anomaly_threshold']:.3f}. "
        "Scores are uncalibrated."
    )

    with st.expander("How to use this app", expanded=True):
        st.markdown(
            "Upload a CSV with one flow per row and every required feature column. "
            "Download the included benign-prototype row as a schema example. The app "
            "ignores extra fields, validates values, and uses the exact preprocessing "
            "pipeline saved by the notebook. Missing values are imputed with a warning; "
            "unknown categories are reported and handled by the trained encoder."
        )

    template = pd.DataFrame([bundle["normal_prototype"]], columns=feature_columns)
    st.download_button(
        "Download one-row CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="unsw_nb15_flow_template.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload network-flow CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            uploaded = pd.read_csv(uploaded_file)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            st.error(f"Could not read the CSV: {exc}")
            st.stop()

        try:
            flows, validation_warnings, _ = validate_flows(uploaded, bundle)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

        for warning in validation_warnings:
            st.warning(warning)

        try:
            probabilities = supervised_probabilities(supervised_pipeline, flows)
            scores = anomaly_scores(anomaly_pipeline, flows)
        except Exception as exc:
            st.error(
                f"Scoring failed: {type(exc).__name__}: {exc}. "
                "Verify the uploaded data and rerun the notebook to regenerate the bundle."
            )
            st.stop()
        supervised_fired = probabilities >= bundle["supervised_threshold"]
        anomaly_fired = scores >= bundle["anomaly_threshold"]
        reasons = np.select(
            [
                supervised_fired & anomaly_fired,
                supervised_fired & ~anomaly_fired,
                ~supervised_fired & anomaly_fired,
            ],
            ["Both", "Known-attack pattern", "Unusual vs benign"],
            default="Typical",
        )
        rule = bundle["selected_rule"]
        if rule == "supervised-only":
            predictions = supervised_fired
        elif rule == "anomaly-only":
            predictions = anomaly_fired
        elif rule == "OR":
            predictions = supervised_fired | anomaly_fired
        elif rule == "AND":
            predictions = supervised_fired & anomaly_fired
        else:
            st.error(f"Unsupported saved hybrid rule: {rule}")
            st.stop()
        results = pd.DataFrame(
            {
                "Row": np.arange(1, len(flows) + 1),
                "Supervised probability": probabilities,
                "Anomaly score": scores,
                "Supervised threshold": bundle["supervised_threshold"],
                "Anomaly threshold": bundle["anomaly_threshold"],
                "Reason": reasons,
                "Review result": np.where(predictions, "Anomalous - review", "Typical"),
            }
        )

        flagged_count = int(predictions.sum())
        left, right = st.columns(2)
        left.metric("Flows to review", f"{flagged_count:,}")
        right.metric("Flows scored", f"{len(flows):,}")
        st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button(
            "Download predictions",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="unsw_nb15_predictions.csv",
            mime="text/csv",
        )

        st.subheader("Global behavior")
        st.caption(
            "Permutation importance measures how much validation average precision "
            "changed when one feature was shuffled. It describes this benchmark model, "
            "not a causal effect."
        )
        importance = pd.DataFrame(bundle["global_importance"])
        st.dataframe(importance.head(12), use_container_width=True, hide_index=True)

        st.subheader("Local review")
        selected_row = st.selectbox(
            "Choose a flow to explain",
            options=list(range(len(flows))),
            format_func=lambda index: f"CSV row {index + 1}",
        )
        try:
            explanation = local_ablation(
                anomaly_pipeline,
                flows.iloc[[selected_row]],
                bundle["normal_prototype"],
                feature_columns,
            )
        except Exception as exc:
            st.error(f"Could not explain this flow: {type(exc).__name__}: {exc}")
            st.stop()
        st.caption(
            "For each feature, this replaces only that value with the benign-training "
            "prototype value and records the score change. This simple ablation is "
            "approximate, ignores feature dependence, and is not causal."
        )
        top_explanation = explanation.head(10).sort_values(
            "Score decrease if replaced"
        )
        chart = top_explanation.set_index("Feature")[
            "Score decrease if replaced"
        ].plot.barh(figsize=(8, 5))
        chart.set_xlabel("Score decrease if replaced")
        chart.set_ylabel("")
        st.pyplot(chart.figure, clear_figure=True)

    st.divider()
    st.caption(
        "UNSW-NB15 is an academic research benchmark with synthetic attacks and "
        "collection-specific patterns. Scores are uncalibrated, and “Typical” does "
        "not guarantee safety. Verify alerts against independent evidence."
    )
