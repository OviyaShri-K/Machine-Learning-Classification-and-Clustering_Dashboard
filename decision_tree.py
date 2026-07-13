import streamlit as st
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def run():

    st.title("🌳 Decision Tree Classifier")

    # ---------------------------------------
    # Load Dataset
    # ---------------------------------------

    try:

        data = pd.read_csv("datasets/train.csv")

    except FileNotFoundError:

        st.error("❌ datasets/train.csv not found")
        return

    # ---------------------------------------
    # Dataset Overview
    # ---------------------------------------

    st.subheader("📋 Titanic Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Passengers",
            len(data)
        )

        st.metric(
            "Total Features",
            len(data.columns)
        )

    with col2:

        st.metric(
            "Missing Values",
            int(data.isnull().sum().sum())
        )

        st.metric(
            "Target Column",
            "Survived"
        )

    st.subheader("📄 Sample Records")

    st.dataframe(
        data.head(10)
    )

    # ---------------------------------------
    # Data Cleaning
    # ---------------------------------------

    data.drop(

        ["PassengerId",
         "Name",
         "Ticket",
         "Cabin"],

        axis=1,

        inplace=True

    )

    data["Age"] = data["Age"].fillna(

        data["Age"].median()

    )

    data["Fare"] = data["Fare"].fillna(

        data["Fare"].median()

    )

    data["Embarked"] = data["Embarked"].fillna(

        data["Embarked"].mode()[0]

    )

    # ---------------------------------------
    # Encoding
    # ---------------------------------------

    sex_encoder = LabelEncoder()

    embarked_encoder = LabelEncoder()

    data["Sex"] = sex_encoder.fit_transform(
        data["Sex"]
    )

    data["Embarked"] = embarked_encoder.fit_transform(
        data["Embarked"]
    )

    # ---------------------------------------
    # Features & Target
    # ---------------------------------------

    X = data.drop(
        "Survived",
        axis=1
    )

    y = data["Survived"]

    # ---------------------------------------
    # Split Dataset
    # ---------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42

    )

    # ---------------------------------------
    # Scaling
    # ---------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        X_train
    )

    X_test = scaler.transform(
        X_test
    )

    # ---------------------------------------
    # Build Decision Tree
    # ---------------------------------------

    model = DecisionTreeClassifier(

        criterion="gini",

        random_state=42

    )

    model.fit(

        X_train,

        y_train

    )

    y_pred = model.predict(

        X_test

    )

    accuracy = accuracy_score(

        y_test,

        y_pred

    )

        # ---------------------------------------
    # Model Performance
    # ---------------------------------------

    st.subheader("📊 Model Evaluation")

    st.write("Accuracy :", round(accuracy,4))
    st.write("Precision :", round(precision_score(y_test,y_pred),4))
    st.write("Recall :", round(recall_score(y_test,y_pred),4))
    st.write("F1 Score :", round(f1_score(y_test,y_pred),4))

    st.subheader("Confusion Matrix")

    st.write(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    st.subheader("Classification Report")

    st.text(
        classification_report(
            y_test,
            y_pred
        )
    )

    # ==================================================
    # Decision Tree Analysis
    # ==================================================

    st.header("🌳 Decision Tree Analysis")

    st.write(
        "Enter Passenger Details to Traverse the Decision Tree"
    )

    col1,col2 = st.columns(2)

    with col1:

        pclass = st.selectbox(
            "Passenger Class",
            [1,2,3]
        )

        age = st.slider(
            "Age",
            1,
            80,
            25
        )

        sibsp = st.slider(
            "Siblings / Spouse",
            0,
            8,
            0
        )

        gender = st.selectbox(
            "Gender",
            ["Male","Female"]
        )

    with col2:

        parch = st.slider(
            "Parents / Children",
            0,
            6,
            0
        )

        fare = st.slider(
            "Fare",
            0,
            550,
            50
        )

        embarked = st.selectbox(
            "Embarked",
            ["C","Q","S"]
        )

    if st.button("🌳 Traverse Tree"):

        gender_value = 1 if gender=="Male" else 0

        embarked_value = embarked_encoder.transform(
            [embarked]
        )[0]

        sample = pd.DataFrame({

            "Pclass":[pclass],

            "Sex":[gender_value],

            "Age":[age],

            "SibSp":[sibsp],

            "Parch":[parch],

            "Fare":[fare],

            "Embarked":[embarked_value]

        })

        sample = scaler.transform(sample)

        prediction = model.predict(sample)

        confidence = model.predict_proba(sample)

        st.subheader("🌳 Decision Tree Result")

        st.info("Tree Traversal Completed Successfully")

        st.markdown("""
### Decision Path

🌱 Root Node

⬇

🌿 Internal Node

⬇

🌿 Decision Node

⬇

🍃 Leaf Node
""")

        if prediction[0]==1:

            st.success("Classification : Category A")

        else:

            st.error("Classification : Category B")

        st.metric(

            "Decision Confidence",

            f"{max(confidence[0])*100:.2f}%"

        )