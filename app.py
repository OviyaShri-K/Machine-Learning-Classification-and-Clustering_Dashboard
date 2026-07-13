import streamlit as st
import importlib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Machine Learning Dashboard",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# Load Algorithm
# -----------------------------
def load_algorithm(module_name):

    try:

        module = importlib.import_module(module_name)
        importlib.reload(module)

        if hasattr(module, "run"):
            module.run()
        else:
            st.error(f"❌ run() function not found in {module_name}.py")

    except ModuleNotFoundError:
        st.error(f"❌ {module_name}.py file not found.")

    except Exception as e:
        st.error(f"❌ Error : {e}")

# =====================================================
# Sidebar
# =====================================================

st.sidebar.title("🤖 Navigation")

page = st.sidebar.radio(

    "Select a Page",

    [

        "🏠 Home",

        "📂 Dataset",

        "📊 Dataset Information",

        "📈 Visualizations",

        "🎯 Train Models",

        "📋 Compare Models",

        "🔮 Prediction",

        "ℹ About"

    ]

)

# =====================================================
# HOME
# =====================================================

if page == "🏠 Home":

    st.title("🤖 Machine Learning Algorithm Dashboard")

    st.markdown("---")

    col1,col2,col3,col4 = st.columns(4)

    col1.metric("Dataset","Titanic")
    col2.metric("Algorithms","11")
    col3.metric("Learning","ML")
    col4.metric("Status","Ready")

    st.markdown("---")

    st.subheader("Project Features")

    st.success("✔ Supervised Learning")

    st.success("✔ Unsupervised Learning")

    st.success("✔ Data Visualization")

    st.success("✔ Model Comparison")

    st.success("✔ User Prediction")

# =====================================================
# DATASET
# =====================================================

elif page == "📂 Dataset":

    import pandas as pd

    st.title("📂 Dataset Explorer")

    learning = st.radio(

        "Select Learning Type",

        [

            "Supervised Learning",

            "Unsupervised Learning"

        ],

        horizontal=True

    )

    st.markdown("---")

    try:

        # =====================================================
        # Supervised Learning
        # =====================================================

        if learning == "Supervised Learning":

            data = pd.read_csv("datasets/train.csv")

            st.success("✅ Titanic Dataset")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Rows", data.shape[0])

            with col2:
                st.metric("Columns", data.shape[1])

            with col3:
                st.metric("Target", "Survived")

            st.subheader("📋 Dataset Preview")

            st.dataframe(data)

            st.subheader("🎯 Target Column")

            st.success("Survived")

            st.subheader("📌 Feature Columns")

            features = list(data.columns)

            features.remove("Survived")

            st.write(features)

            st.subheader("⚠ Missing Values")

            st.dataframe(

                data.isnull().sum().reset_index().rename(

                    columns={

                        "index":"Column",

                        0:"Missing Values"

                    }

                )

            )

        # =====================================================
        # Unsupervised Learning
        # =====================================================

        else:

            data = pd.read_csv("datasets/Mall_Customers.csv")

            st.success("✅ Mall Customers Dataset")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Rows", data.shape[0])

            with col2:
                st.metric("Columns", data.shape[1])

            with col3:
                st.metric("Task", "Clustering")

            st.subheader("📋 Dataset Preview")

            st.dataframe(data)

            st.subheader("📌 Feature Columns")

            st.write(list(data.columns))

            st.info(
                "This dataset does not contain a target column. It is used for Clustering Algorithms."
            )

            st.subheader("⚠ Missing Values")

            st.dataframe(

                data.isnull().sum().reset_index().rename(

                    columns={

                        "index":"Column",

                        0:"Missing Values"

                    }

                )

            )

    except FileNotFoundError:

        st.error("❌ Dataset file not found.")

    except Exception as e:

        st.error(f"❌ Error : {e}")

# =====================================================
# DATASET INFO
# =====================================================

elif page == "📊 Dataset Information":

    import pandas as pd

    st.title("📊 Dataset Information")

    try:

        data = pd.read_csv("datasets/train.csv")

        st.write(data.describe())

        st.write("Shape :",data.shape)

        st.write("Missing Values")

        st.write(data.isnull().sum())

    except:

        st.error("Dataset not found.")

# =====================================================
# VISUALIZATION
# =====================================================

elif page == "📈 Visualizations":

    import pandas as pd
    import matplotlib.pyplot as plt

    st.title("📈 Data Visualizations")

    data = pd.read_csv("datasets/train.csv")

    col1, col2 = st.columns(2)

    with col1:

        graph = st.selectbox(

            "📊 Select Visualization",

            [

                "Passenger Class",

                "Gender Distribution",

                "Age Distribution",

                "Fare Distribution",

                "Embarked Distribution",

                "Survival Count"

            ]

        )

    with col2:

        chart = st.selectbox(

            "📈 Select Chart Type",

            [

                "Bar Chart",

                "Line Chart",

                "Histogram",

                "Pie Chart",

                "Box Plot",

                "Area Chart"

            ]

        )

    fig, ax = plt.subplots(figsize=(8,5))

    # -------------------------------------
    # Passenger Class
    # -------------------------------------

    if graph == "Passenger Class":

        if chart == "Bar Chart":

            data["Pclass"].value_counts().plot(kind="bar", ax=ax)

        elif chart == "Line Chart":

            data["Pclass"].value_counts().plot(kind="line", ax=ax)

        elif chart == "Pie Chart":

            data["Pclass"].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )

            ax.set_ylabel("")

        elif chart == "Histogram":

            data["Pclass"].plot(
                kind="hist",
                bins=5,
                ax=ax
            )

        elif chart == "Box Plot":

            ax.boxplot(data["Pclass"])

        elif chart == "Area Chart":

            st.area_chart(data["Pclass"])
            st.stop()

    # -------------------------------------
    # Gender
    # -------------------------------------

    elif graph == "Gender Distribution":

        if chart == "Bar Chart":

            data["Sex"].value_counts().plot(kind="bar", ax=ax)

        elif chart == "Line Chart":

            data["Sex"].value_counts().plot(kind="line", ax=ax)

        elif chart == "Pie Chart":

            data["Sex"].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )

            ax.set_ylabel("")

        else:

            st.warning("Selected chart is not suitable for Gender.")

            st.stop()

    # -------------------------------------
    # Age
    # -------------------------------------

    elif graph == "Age Distribution":

        if chart == "Histogram":

            data["Age"].plot(kind="hist", bins=20, ax=ax)

        elif chart == "Box Plot":

            ax.boxplot(data["Age"].dropna())

        elif chart == "Line Chart":

            data["Age"].plot(kind="line", ax=ax)

        elif chart == "Area Chart":

            st.area_chart(data["Age"])

            st.stop()

        elif chart == "Bar Chart":

            data["Age"].head(20).plot(kind="bar", ax=ax)

        else:

            st.warning("Pie chart not suitable for Age.")

            st.stop()

    # -------------------------------------
    # Fare
    # -------------------------------------

    elif graph == "Fare Distribution":

        if chart == "Histogram":

            data["Fare"].plot(kind="hist", bins=20, ax=ax)

        elif chart == "Box Plot":

            ax.boxplot(data["Fare"])

        elif chart == "Line Chart":

            data["Fare"].plot(kind="line", ax=ax)

        elif chart == "Area Chart":

            st.area_chart(data["Fare"])

            st.stop()

        elif chart == "Bar Chart":

            data["Fare"].head(20).plot(kind="bar", ax=ax)

        else:

            st.warning("Pie chart not suitable for Fare.")

            st.stop()

    # -------------------------------------
    # Embarked
    # -------------------------------------

    elif graph == "Embarked Distribution":

        if chart == "Bar Chart":

            data["Embarked"].value_counts().plot(kind="bar", ax=ax)

        elif chart == "Pie Chart":

            data["Embarked"].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )

            ax.set_ylabel("")

        elif chart == "Line Chart":

            data["Embarked"].value_counts().plot(kind="line", ax=ax)

        else:

            st.warning("Selected chart is not suitable.")

            st.stop()

    # -------------------------------------
    # Survival
    # -------------------------------------

    elif graph == "Survival Count":

        if chart == "Bar Chart":

            data["Survived"].value_counts().plot(kind="bar", ax=ax)

        elif chart == "Pie Chart":

            data["Survived"].value_counts().plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax
            )

            ax.set_ylabel("")

        elif chart == "Line Chart":

            data["Survived"].value_counts().plot(kind="line", ax=ax)

        else:

            st.warning("Selected chart is not suitable.")

            st.stop()

    plt.tight_layout()

    st.pyplot(fig)

# =====================================================
# TRAIN MODELS
# =====================================================

elif page == "🎯 Train Models":

    st.title("🎯 Machine Learning Models")

    learning_type = st.radio(

        "Select Learning Type",

        [

            "Supervised Learning",

            "Unsupervised Learning"

        ],

        horizontal=True

    )

    st.markdown("---")

    # ======================================================
    # SUPERVISED LEARNING
    # ======================================================

    if learning_type == "Supervised Learning":

        st.success("✅ Supervised Learning Algorithms")

        model = st.selectbox(

            "Choose Algorithm",

            [

                "Logistic Regression",

                "Decision Tree",

                "Random Forest",

                "KNN",

                "SVM"

            ]

        )

        if model == "Logistic Regression":

            load_algorithm("logistic_regression")

        elif model == "Decision Tree":

            load_algorithm("decision_tree")

        elif model == "Random Forest":

            load_algorithm("random_forest")

        elif model == "KNN":

            load_algorithm("knn")

        elif model == "SVM":

            load_algorithm("svm")

    # ======================================================
    # UNSUPERVISED LEARNING
    # ======================================================

    else:

        st.success("✅ Unsupervised Learning Algorithms")

        model = st.selectbox(

            "Choose Algorithm",

            [

                "K-Means",

                "DBSCAN",

                "Gaussian Mixture Model (GMM)",

                "Mean Shift",

                "Spectral Clustering",

                "Agglomerative Clustering"

            ]

        )

        if model == "K-Means":

            load_algorithm("kmeans")

        elif model == "DBSCAN":

            load_algorithm("dbscan")

        elif model == "Gaussian Mixture Model (GMM)":

            load_algorithm("gmm")

        elif model == "Mean Shift":

            load_algorithm("mean_shift")

        elif model == "Spectral Clustering":

            load_algorithm("spectral_clustering")

        elif model == "Agglomerative Clustering":

            load_algorithm("agglomerative_clustering")

# =====================================================
# MODEL COMPARISON
# =====================================================

elif page=="📋 Compare Models":

    import pandas as pd

    st.title("📋 Model Comparison")

    result=pd.DataFrame({

        "Algorithm":[

            "Logistic Regression",

            "Decision Tree",

            "Random Forest",

            "KNN",

            "SVM"

        ],

        "Accuracy":[

            0.84,

            0.82,

            0.86,

            0.83,

            0.85

        ]

    })

    st.dataframe(result)

    st.bar_chart(result.set_index("Algorithm"))

# =====================================================
# PREDICTION
# =====================================================

elif page=="🔮 Prediction":

    st.title("🔮 Prediction")

    st.info("Please open Train Models page and select an algorithm to perform prediction.")

# =====================================================
# ABOUT
# =====================================================

elif page == "ℹ About":

    st.title("ℹ About Project")

    st.write(
        "Machine Learning Algorithm Dashboard"
    )

    st.markdown("---")

    st.subheader(
        "📊 Supervised Learning"
    )

    st.write(
        "Dataset : Titanic Dataset (train.csv)"
    )

    st.write("• Logistic Regression")

    st.write("• Decision Tree")

    st.write("• Random Forest")

    st.write("• K-Nearest Neighbors (KNN)")

    st.write("• Support Vector Machine (SVM)")

    st.markdown("---")

    st.subheader(
        "📈 Unsupervised Learning"
    )

    st.write(
        "Dataset : Mall Customers Dataset (Mall_Customers.csv)"
    )

    st.write("• K-Means Clustering")

    st.write("• DBSCAN")

    st.write(
        "• Gaussian Mixture Model (GMM)"
    )

    st.write("• Mean Shift")

    st.write(
        "• Spectral Clustering"
    )

    st.write(
        "• Agglomerative Clustering"
    )

    st.markdown("---")

    st.subheader(
        "🛠 Technologies Used"
    )

    st.write("• Python")

    st.write("• Streamlit")

    st.write("• Scikit-Learn")

    st.write("• Pandas")

    st.write("• NumPy")

    st.write("• Matplotlib")

    st.success(
        "✅ Project Developed Using Streamlit & Scikit-Learn"
    )