import streamlit as st
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score


def run():

    st.title("🎯 K-Means Clustering")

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

    model = KMeans(

        n_clusters=5,

        random_state=42,

        n_init=10

    )

    clusters = model.fit_predict(
        scaled_data
    )

    dataset["Cluster"] = clusters

    inertia = model.inertia_

    silhouette = silhouette_score(
        scaled_data,
        clusters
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
        "🎯 Predict Cluster"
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

        prediction = model.predict(
            user_scaled
        )[0]

        st.subheader(
            "🎯 Cluster Result"
        )

        st.metric(
            "Assigned Cluster",
            f"Cluster {prediction}"
        )

        if prediction == 0:

            st.info(
                "💰 High Income Customers"
            )

        elif prediction == 1:

            st.info(
                "🛍️ Frequent Shoppers"
            )

        elif prediction == 2:

            st.info(
                "📈 Premium Customers"
            )

        elif prediction == 3:

            st.info(
                "🎯 Target Customers"
            )

        else:

            st.info(
                "👥 General Customers"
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
    # Model Metrics
    # ======================================

    st.subheader(
        "📈 Clustering Metrics"
    )

    st.write(
        "Inertia Score :",
        round(
            inertia,
            2
        )
    )

    st.write(
        "Silhouette Score :",
        round(
            silhouette,
            4
        )
    )

    # ======================================
    # Fine Tuning
    # ======================================

    st.subheader(
        "⚙️ Fine Tuning"
    )

    best_score = -1
    best_k = 2

    for k in range(2, 11):

        temp_model = KMeans(

            n_clusters=k,

            random_state=42,

            n_init=10

        )

        temp_cluster = temp_model.fit_predict(
            scaled_data
        )

        score = silhouette_score(
            scaled_data,
            temp_cluster
        )

        if score > best_score:

            best_score = score

            best_k = k

    st.write(
        "Best Number of Clusters :",
        best_k
    )

    st.write(
        "Best Silhouette Score :",
        round(
            best_score,
            4
        )
    )

    st.success(
        "✅ K-Means Completed Successfully"
    )