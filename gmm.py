import streamlit as st
import pandas as pd

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import silhouette_score


def run():

    st.title("🟣 Gaussian Mixture Model (GMM)")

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

    model = GaussianMixture(

        n_components=5,

        random_state=42

    )

    model.fit(
        scaled_data
    )

    clusters = model.predict(
        scaled_data
    )

    dataset["Cluster"] = clusters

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
        "🟣 Predict Cluster"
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

        probability = model.predict_proba(
            user_scaled
        )[0]

        confidence = round(
            max(probability) * 100,
            2
        )

        st.subheader(
            "🟣 GMM Result"
        )

        st.metric(
            "Predicted Cluster",
            f"Cluster {prediction}"
        )

        st.metric(
            "Cluster Probability",
            f"{confidence}%"
        )

        if confidence > 80:

            st.success(
                "🎯 Strong Cluster Membership"
            )

        elif confidence > 60:

            st.info(
                "📊 Moderate Cluster Membership"
            )

        else:

            st.warning(
                "⚠️ Weak Cluster Membership"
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
        "📈 GMM Metrics"
    )

    st.write(
        "Number of Clusters :",
        len(
            set(clusters)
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

    best_cluster = 2

    for n in range(2, 11):

        temp_model = GaussianMixture(

            n_components=n,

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
        "Best Number of Components :",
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
        "✅ GMM Completed Successfully"
    )