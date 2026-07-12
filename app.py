from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

sys.path.append(str(SRC_DIR))

from recommendations import get_recommendation, create_farmer_report


MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

CLUSTER_ANALYSIS_PATH = BASE_DIR / "outputs" / "cluster_analysis.csv"
CLUSTER_PLOT_PATH = BASE_DIR / "outputs" / "cluster_plot.png"
ELBOW_PLOT_PATH = BASE_DIR / "outputs" / "elbow_plot.png"
SILHOUETTE_PLOT_PATH = BASE_DIR / "outputs" / "silhouette_plot.png"


FEATURE_COLUMNS = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Farmer Guider AI",
    page_icon="🌱",
    layout="wide",
)


# ==================================================
# LOAD MODEL AND DATA
# ==================================================

@st.cache_resource
def load_model_assets():
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    return scaler, model


@st.cache_data
def load_cluster_analysis():
    return pd.read_csv(
        CLUSTER_ANALYSIS_PATH,
        index_col="cluster",
    )


try:
    scaler, model = load_model_assets()
    cluster_analysis = load_cluster_analysis()

except FileNotFoundError as error:
    st.error(
        "Required model/output files are missing. "
        "Run train_model.py and analyze_clusters.py first."
    )

    st.exception(error)
    st.stop()


# ==================================================
# DISTANCE-BASED MATCH SCORE
#
# This is NOT a statistical probability.
# It is a simple similarity indicator based on
# distance to the assigned K-Means centroid.
# ==================================================

def calculate_match_score(scaled_input, cluster_id):
    center = model.cluster_centers_[cluster_id]

    assigned_distance = np.linalg.norm(
        scaled_input[0] - center
    )

    all_distances = np.linalg.norm(
        model.cluster_centers_ - scaled_input[0],
        axis=1,
    )

    average_distance = np.mean(all_distances)

    score = 100 * np.exp(
        -assigned_distance / (average_distance + 1e-8)
    )

    score = np.clip(score, 0, 100)

    return float(score), float(assigned_distance)


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🌱 Farmer Guider AI")

    st.write(
        "An unsupervised machine-learning application "
        "that groups similar farming conditions using "
        "K-Means Clustering."
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Farmer Advisor",
            "Cluster Explorer",
            "Model Insights",
            "About Project",
        ],
    )

    st.divider()

    st.caption(
        "Model: K-Means Clustering"
    )

    st.caption(
        f"Final clusters: {model.n_clusters}"
    )

    st.caption(
        "Input features: 7"
    )


# ==================================================
# FARMER ADVISOR PAGE
# ==================================================

if page == "Farmer Advisor":

    st.title("🌾 Farmer Guider AI")

    st.write(
        "Enter soil and weather conditions to find the "
        "most similar farmer cluster and receive "
        "cluster-based farming guidance."
    )

    st.info(
        "The crop label is not used for prediction. "
        "The application uses only soil, nutrient, "
        "temperature, humidity, pH, and rainfall data."
    )

    st.divider()

    st.subheader("Enter Farmer Conditions")


    with st.form("farmer_input_form"):

        col1, col2, col3 = st.columns(3)


        with col1:

            nitrogen = st.number_input(
                "Nitrogen (N)",
                min_value=0.0,
                max_value=200.0,
                value=50.0,
                step=1.0,
            )

            phosphorus = st.number_input(
                "Phosphorus (P)",
                min_value=0.0,
                max_value=200.0,
                value=50.0,
                step=1.0,
            )

            potassium = st.number_input(
                "Potassium (K)",
                min_value=0.0,
                max_value=250.0,
                value=50.0,
                step=1.0,
            )


        with col2:

            temperature = st.number_input(
                "Temperature (°C)",
                min_value=0.0,
                max_value=60.0,
                value=25.0,
                step=0.1,
            )

            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=0.1,
            )


        with col3:

            ph = st.number_input(
                "Soil pH",
                min_value=0.0,
                max_value=14.0,
                value=6.5,
                step=0.1,
            )

            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0.0,
                max_value=500.0,
                value=100.0,
                step=1.0,
            )


        submitted = st.form_submit_button(
            "Analyze Farming Conditions",
            use_container_width=True,
        )


    if submitted:

        farmer_data = {
            "N": nitrogen,
            "P": phosphorus,
            "K": potassium,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall,
        }


        input_df = pd.DataFrame(
            [farmer_data],
            columns=FEATURE_COLUMNS,
        )


        scaled_input = scaler.transform(input_df)


        cluster_id = int(
            model.predict(scaled_input)[0]
        )


        recommendation = get_recommendation(
            cluster_id
        )


        match_score, centroid_distance = (
            calculate_match_score(
                scaled_input,
                cluster_id,
            )
        )


        st.divider()

        st.success(
            "Farmer conditions analyzed successfully."
        )


        st.subheader("Analysis Result")


        result_col1, result_col2, result_col3 = (
            st.columns(3)
        )


        result_col1.metric(
            "Predicted Cluster",
            f"Cluster {cluster_id}",
        )


        result_col2.metric(
            "Cluster Profile",
            recommendation["name"],
        )


        result_col3.metric(
            "Similarity Indicator",
            f"{match_score:.1f}%",
        )


        st.caption(
            "The similarity indicator is a distance-based "
            "heuristic, not a statistical probability or "
            "model confidence score."
        )


        st.subheader("Cluster Description")

        st.write(
            recommendation["description"]
        )


        st.subheader("Representative Crops")

        st.write(
            ", ".join(
                recommendation[
                    "representative_crops"
                ]
            )
        )


        st.divider()

        st.subheader("Farmer Recommendations")


        advice_col1, advice_col2, advice_col3 = (
            st.columns(3)
        )


        with advice_col1:

            st.markdown("### 💧 Irrigation Advice")

            st.write(
                recommendation["irrigation"]
            )


        with advice_col2:

            st.markdown("### 🧪 Fertilizer Suggestion")

            st.write(
                recommendation["fertilizer"]
            )


        with advice_col3:

            st.markdown("### 🌱 Soil Management")

            st.write(
                recommendation[
                    "soil_management"
                ]
            )


        st.divider()

        st.subheader("Cluster Comparison")


        farmer_series = pd.Series(
            farmer_data,
            name="Farmer Input",
        )


        cluster_average = (
            cluster_analysis
            .loc[cluster_id, FEATURE_COLUMNS]
        )


        comparison_df = pd.DataFrame(
            {
                "Farmer Input": farmer_series,
                "Cluster Average": cluster_average,
            }
        )


        st.dataframe(
            comparison_df,
            use_container_width=True,
        )


        st.caption(
            f"Distance to assigned centroid: "
            f"{centroid_distance:.3f}"
        )


        st.divider()

        report = create_farmer_report(
            cluster_id,
            farmer_data,
        )


        st.download_button(
            label="Download Farmer Recommendation Report",
            data=report,
            file_name=(
                f"farmer_cluster_{cluster_id}_report.txt"
            ),
            mime="text/plain",
            use_container_width=True,
        )


# ==================================================
# CLUSTER EXPLORER PAGE
# ==================================================

elif page == "Cluster Explorer":

    st.title("🔎 Cluster Explorer")

    st.write(
        "Explore the seven farmer groups discovered by "
        "the K-Means model."
    )


    selected_cluster = st.selectbox(
        "Select Cluster",
        sorted(cluster_analysis.index.tolist()),
        format_func=lambda value: f"Cluster {value}",
    )


    recommendation = get_recommendation(
        selected_cluster
    )


    st.subheader(
        recommendation["name"]
    )


    st.write(
        recommendation["description"]
    )


    st.subheader("Representative Crops")

    st.write(
        ", ".join(
            recommendation["representative_crops"]
        )
    )


    st.subheader("Average Cluster Conditions")


    profile = (
        cluster_analysis
        .loc[selected_cluster]
        .to_frame("Average Value")
    )


    st.dataframe(
        profile,
        use_container_width=True,
    )


    st.subheader("Cluster Recommendations")


    col1, col2, col3 = st.columns(3)


    with col1:

        st.markdown("### 💧 Irrigation")

        st.write(
            recommendation["irrigation"]
        )


    with col2:

        st.markdown("### 🧪 Fertilizer")

        st.write(
            recommendation["fertilizer"]
        )


    with col3:

        st.markdown("### 🌱 Soil Management")

        st.write(
            recommendation["soil_management"]
        )


    if CLUSTER_PLOT_PATH.exists():

        st.subheader("PCA Cluster Visualization")

        st.image(
            str(CLUSTER_PLOT_PATH),
            use_container_width=True,
        )

        st.caption(
            "PCA reduces the seven standardized features "
            "to two dimensions for visualization. The first "
            "two components explain 46.07% of total variance, "
            "so this plot is an approximate 2D representation."
        )


# ==================================================
# MODEL INSIGHTS PAGE
# ==================================================

elif page == "Model Insights":

    st.title("📊 Model Insights")


    metric_col1, metric_col2, metric_col3 = (
        st.columns(3)
    )


    metric_col1.metric(
        "Dataset Samples",
        "2,200",
    )


    metric_col2.metric(
        "Input Features",
        "7",
    )


    metric_col3.metric(
        "Final Clusters",
        model.n_clusters,
    )


    st.divider()


    st.subheader("Elbow Method")


    if ELBOW_PLOT_PATH.exists():

        st.image(
            str(ELBOW_PLOT_PATH),
            use_container_width=True,
        )


    st.write(
        "The Elbow Method compares within-cluster inertia "
        "for different values of K. The curve gradually "
        "flattens as the number of clusters increases."
    )


    st.subheader("Silhouette Score Analysis")


    if SILHOUETTE_PLOT_PATH.exists():

        st.image(
            str(SILHOUETTE_PLOT_PATH),
            use_container_width=True,
        )


    st.write(
        "K=2 achieved the highest Silhouette Score of "
        "approximately 0.4168, but it produced highly "
        "imbalanced and overly broad groups. K=7 was "
        "selected after considering the Elbow Method, "
        "Silhouette Score, cluster interpretability, "
        "and usefulness for farmer recommendations."
    )


    st.subheader("Cluster Profiles")


    st.dataframe(
        cluster_analysis,
        use_container_width=True,
    )


    if CLUSTER_PLOT_PATH.exists():

        st.subheader("PCA Visualization")

        st.image(
            str(CLUSTER_PLOT_PATH),
            use_container_width=True,
        )


# ==================================================
# ABOUT PAGE
# ==================================================

else:

    st.title("ℹ️ About Farmer Guider AI")


    st.write(
        "Farmer Guider AI is an unsupervised machine-learning "
        "capstone project that groups farming environments "
        "with similar soil, nutrient, and weather conditions."
    )


    st.subheader("Machine Learning Workflow")


    st.markdown(
        """
        1. Load and explore the Crop Recommendation Dataset.
        2. Check missing values and data quality.
        3. Remove the crop label from model training.
        4. Standardize seven numerical input features.
        5. Evaluate K-Means models using the Elbow Method.
        6. Calculate Silhouette Scores.
        7. Select the final number of clusters.
        8. Train and save the final K-Means model.
        9. Analyze cluster characteristics.
        10. Use PCA for two-dimensional visualization.
        11. Generate cluster-based farmer recommendations.
        12. Deploy the prediction workflow using Streamlit.
        """
    )


    st.subheader("Bonus Features")


    st.markdown(
        """
        - Interactive Streamlit dashboard.
        - PCA cluster visualization.
        - Cluster profile explorer.
        - Representative crop analysis.
        - Distance-based similarity indicator.
        - Farmer-to-cluster comparison.
        - Downloadable recommendation report.
        """
    )


    st.warning(
        "This application provides educational "
        "decision-support suggestions. Outputs should "
        "not replace soil testing, local weather analysis, "
        "crop-stage assessment, or professional agricultural advice."
    )