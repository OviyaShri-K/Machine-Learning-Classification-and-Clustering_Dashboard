import streamlit as st
import pandas as pd

from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score


def run():

    st.title("🌈 Spectral Clustering")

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

    model = SpectralClustering(

        n_clusters=5,

        affinity="nearest_neighbors",

        random_state=42

    )

    clusters = model.fit_predict(
        scaled_data
    )

    dataset["Cluster"] = clusters

    silhouette = silhouette_score(
        scaled_data,
        clusters
    )

    unique_clusters = len(
        set(clusters)
    )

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
        "🌈 Find Community"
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
            "🌈 Spectral Community Result"
        )

        st.metric(
            "Detected Community",
            f"Community {cluster_result}"
        )

        st.metric(
            "Total Communities",
            unique_clusters
        )

        if cluster_result == 0:

            st.info(
                "🌟 Elite Customer Community"
            )

        elif cluster_result == 1:

            st.info(
                "🛍️ Active Shopper Community"
            )

        elif cluster_result == 2:

            st.info(
                "💰 Premium Spending Community"
            )

        elif cluster_result == 3:

            st.info(
                "📈 Growth Potential Community"
            )

        else:

            st.info(
                "👥 General Customer Community"
            )

    # ======================================
    # Community Distribution
    # ======================================

    st.markdown("---")

    st.subheader(
        "📊 Community Distribution"
    )

    community_count = dataset[
        "Cluster"
    ].value_counts()

    st.bar_chart(
        community_count
    )

    # ======================================
    # Metrics
    # ======================================

    st.subheader(
        "📈 Spectral Metrics"
    )

    st.write(
        "Total Communities :",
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
        "Affinity Method :",
        "Nearest Neighbors"
    )

    # ======================================
    # Fine Tuning
    # ======================================

    st.subheader(
        "⚙️ Fine Tuning"
    )

    best_score = -1

    best_cluster = 2

    for n in range(2, 11):

        temp_model = SpectralClustering(

            n_clusters=n,

            affinity="nearest_neighbors",

            random_state=42

        )

        temp_clusters = temp_model.fit_predict(
            scaled_data
        )

        score = silhouette_score(
            scaled_data,
            temp_clusters
        )

        if score > best_score:

            best_score = score

            best_cluster = n

    st.write(
        "Best Number of Communities :",
        best_cluster
    )

    st.write(
        "Best Silhouette Score :",
        round(
            best_score,
            4
        )
    )

    st.success(
        "✅ Spectral Clustering Completed Successfully"
    )