import streamlit as st
import pandas as pd

from sklearn.cluster import MeanShift
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score


def run():

    st.title("🟠 Mean Shift Clustering")

    try:

        data = pd.read_csv(
            "datasets/Mall_Customers.csv"
        )

    except FileNotFoundError:

        st.error(
            "❌ datasets/Mall_Customers.csv not found."
        )

        return

    # ======================================
    # Dataset Preview
    # ======================================

    st.subheader(
        "📄 Dataset Preview"
    )

    st.dataframe(
        data.head()
    )

    # ======================================
    # Preprocessing
    # ======================================

    dataset = data.copy()

    if "Gender" in dataset.columns:

        le = LabelEncoder()

        dataset["Gender"] = le.fit_transform(
            dataset["Gender"]
        )

    features = dataset.drop(
        columns=["CustomerID"],
        errors="ignore"
    )

    scaler = StandardScaler()

    scaled_data = scaler.fit_transform(
        features
    )

    # ======================================
    # Model
    # ======================================

    model = MeanShift()

    clusters = model.fit_predict(
        scaled_data
    )

    dataset["Cluster"] = clusters

    unique_clusters = len(
        set(clusters)
    )

    try:

        silhouette = silhouette_score(
            scaled_data,
            clusters
        )

    except:

        silhouette = 0

    st.success(
        "✅ Model Trained Successfully"
    )

    # ======================================
    # User Input
    # ======================================

    st.subheader(
        "📝 Customer Details"
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    age = st.slider(
        "Age",
        18,
        70,
        30
    )

    income = st.slider(
        "Annual Income (k$)",
        10,
        150,
        50
    )

    spending = st.slider(
        "Spending Score",
        1,
        100,
        50
    )

    # ======================================
    # Prediction
    # ======================================

    if st.button(
        "🟠 Find Group"
    ):

        gender_value = 1 if gender == "Male" else 0

        user_data = pd.DataFrame({

            "Gender": [gender_value],

            "Age": [age],

            "Annual Income (k$)": [income],

            "Spending Score (1-100)": [spending]

        })

        user_scaled = scaler.transform(
            user_data
        )

        distances = (
            (
                scaled_data - user_scaled
            ) ** 2
        ).sum(
            axis=1
        )

        nearest_index = distances.argmin()

        cluster_result = clusters[
            nearest_index
        ]

        st.subheader(
            "🟠 Mean Shift Result"
        )

        st.metric(
            "Detected Group",
            f"Group {cluster_result}"
        )

        st.metric(
            "Total Groups",
            unique_clusters
        )

        if cluster_result == 0:

            st.info(
                "⭐ Core Customer Group"
            )

        elif cluster_result == 1:

            st.info(
                "💰 Premium Customer Group"
            )

        elif cluster_result == 2:

            st.info(
                "🛍️ Frequent Shopping Group"
            )

        else:

            st.info(
                "👥 General Customer Group"
            )

    # ======================================
    # Cluster Distribution
    # ======================================

    st.markdown("---")

    st.subheader(
        "📊 Group Distribution"
    )

    cluster_count = dataset[
        "Cluster"
    ].value_counts()

    st.bar_chart(
        cluster_count
    )

    # ======================================
    # Metrics
    # ======================================

    st.subheader(
        "📈 Mean Shift Metrics"
    )

    st.write(
        "Total Groups Detected :",
        unique_clusters
    )

    st.write(
        "Silhouette Score :",
        round(
            silhouette,
            4
        )
    )

    st.write(
        "Cluster Centers Found :",
        len(
            model.cluster_centers_
        )
    )

    # ======================================
    # Fine Tuning
    # ======================================

    st.subheader(
        "⚙️ Fine Tuning"
    )

    st.write(
        "Bandwidth Selection : Automatic"
    )

    st.write(
        "Cluster Centers :",
        len(
            model.cluster_centers_
        )
    )

    st.write(
        "Best Silhouette Score :",
        round(
            silhouette,
            4
        )
    )

    st.success(
        "✅ Mean Shift Completed Successfully"
    )