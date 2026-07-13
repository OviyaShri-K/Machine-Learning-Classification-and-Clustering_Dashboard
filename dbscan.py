import streamlit as st
import pandas as pd

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score


def run():

    st.title("🔵 DBSCAN Clustering")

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

    model = DBSCAN(
        eps=0.8,
        min_samples=5
    )

    clusters = model.fit_predict(
        scaled_data
    )

    dataset["Cluster"] = clusters

    unique_clusters = len(
        set(clusters)
    )

    if -1 in clusters:

        unique_clusters -= 1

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
        "🔵 Find Cluster"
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

        distances = ((scaled_data - user_scaled) ** 2).sum(axis=1)

        nearest_index = distances.argmin()

        cluster_result = clusters[
            nearest_index
        ]

        st.subheader(
            "🔵 DBSCAN Result"
        )

        if cluster_result == -1:

            st.error(
                "⚠️ Noise Point Detected"
            )

        else:

            st.success(
                f"✅ Assigned to Cluster {cluster_result}"
            )

    # ======================================
    # Cluster Distribution
    # ======================================

    st.markdown("---")

    st.subheader(
        "📊 Cluster Distribution"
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
        "📈 DBSCAN Metrics"
    )

    st.write(
        "Number of Clusters :",
        unique_clusters
    )

    st.write(
        "Silhouette Score :",
        round(
            silhouette,
            4
        )
    )

    noise_count = list(
        clusters
    ).count(-1)

    st.write(
        "Noise Points :",
        noise_count
    )

    # ======================================
    # Fine Tuning
    # ======================================

    st.subheader(
        "⚙️ Fine Tuning"
    )

    best_score = -1

    best_eps = 0.5

    for eps in [

        0.3,
        0.5,
        0.7,
        0.9,
        1.1

    ]:

        temp_model = DBSCAN(

            eps=eps,

            min_samples=5

        )

        temp_clusters = temp_model.fit_predict(
            scaled_data
        )

        try:

            score = silhouette_score(
                scaled_data,
                temp_clusters
            )

            if score > best_score:

                best_score = score

                best_eps = eps

        except:

            pass

    st.write(
        "Best EPS :",
        best_eps
    )

    st.write(
        "Best Silhouette Score :",
        round(
            best_score,
            4
        )
    )

    st.success(
        "✅ DBSCAN Completed Successfully"
    )