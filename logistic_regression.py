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

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def run():

    st.title("📈 Logistic Regression")

    # ---------------------------------------
    # Load Dataset
    # ---------------------------------------

    try:

        data = pd.read_csv("datasets/train.csv")

    except FileNotFoundError:

        st.error("❌ datasets/train.csv not found")
        return

    except Exception as e:

        st.error(e)
        return

    # ---------------------------------------
    # Dataset Preview
    # ---------------------------------------

    st.subheader("📄 Dataset Preview")

    st.dataframe(data.head())

    st.subheader("Dataset Shape")

    st.write(data.shape)

    st.subheader("Dataset Information")

    st.write(data.describe())

    # ---------------------------------------
    # Remove Unwanted Columns
    # ---------------------------------------

    remove_columns = [

        "PassengerId",

        "Name",

        "Ticket",

        "Cabin"

    ]

    for col in remove_columns:

        if col in data.columns:

            data.drop(
                col,
                axis=1,
                inplace=True
            )

    # ---------------------------------------
    # Handle Missing Values
    # ---------------------------------------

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
    # Encode Categorical Columns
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
    # Train Test Split
    # ---------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42

    )

    # ---------------------------------------
    # Feature Scaling
    # ---------------------------------------

    scaler = StandardScaler()

    X_train = scaler.fit_transform(

        X_train

    )

    X_test = scaler.transform(

        X_test

    )

    # ---------------------------------------
    # Train Logistic Regression Model
    # ---------------------------------------

    model = LogisticRegression(

        max_iter=1000,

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

    st.subheader("📊 Model Performance")

    precision = precision_score(
        y_test,
        y_pred
    )

    recall = recall_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred
    )

    st.write("Accuracy :", round(accuracy, 4))
    st.write("Precision :", round(precision, 4))
    st.write("Recall :", round(recall, 4))
    st.write("F1 Score :", round(f1, 4))

    # ---------------------------------------
    # Confusion Matrix
    # ---------------------------------------

    st.subheader("Confusion Matrix")

    st.write(

        confusion_matrix(

            y_test,

            y_pred

        )

    )

    # ---------------------------------------
    # Classification Report
    # ---------------------------------------

    st.subheader("Classification Report")

    st.text(

        classification_report(

            y_test,

            y_pred

        )

    )

    # ---------------------------------------
    # Passenger Details
    # ---------------------------------------

    st.subheader("📝 Passenger Details")

    col1, col2 = st.columns(2)

    with col1:

        pclass = st.selectbox(

            "Passenger Class",

            [1, 2, 3]

        )

        gender = st.selectbox(

            "Gender",

            ["Male", "Female"]

        )

        age = st.number_input(

            "Age",

            1,

            100,

            25

        )

        sibsp = st.number_input(

            "Siblings / Spouse",

            0,

            10,

            0

        )

    with col2:

        parch = st.number_input(

            "Parents / Children",

            0,

            10,

            0

        )

        fare = st.number_input(

            "Fare",

            0.0,

            600.0,

            50.0

        )

        embarked = st.selectbox(

            "Embarked",

            ["C", "Q", "S"]

        )

    # ---------------------------------------
    # Prediction
    # ---------------------------------------

    if st.button("Predict"):

        if gender == "Male":

            gender = sex_encoder.transform(

                ["male"]

            )[0]

        else:

            gender = sex_encoder.transform(

                ["female"]

            )[0]

        embarked = embarked_encoder.transform(

            [embarked]

        )[0]

        user_data = pd.DataFrame({

            "Pclass":[pclass],

            "Sex":[gender],

            "Age":[age],

            "SibSp":[sibsp],

            "Parch":[parch],

            "Fare":[fare],

            "Embarked":[embarked]

        })

        user_data = scaler.transform(

            user_data

        )

        prediction = model.predict(

            user_data

        )

        probability = model.predict_proba(

            user_data

        )

        survive = probability[0][1] * 100

        not_survive = probability[0][0] * 100

        st.subheader("🎯 Prediction Result")

        if prediction[0] == 1:

            st.success("✅ Passenger Will Survive")

        else:

            st.error("❌ Passenger Will Not Survive")

        st.markdown("### Probability")

        st.success(

            f"🟢 Survive : {survive:.2f}%"

        )

        st.error(

            f"🔴 Not Survive : {not_survive:.2f}%"

        )

        st.info(

            f"📈 Model Accuracy : {accuracy*100:.2f}%"

        )

           # ---------------------------------------
    # Fine Tuning
    # ---------------------------------------

    st.subheader("⚙️ Fine Tuning")

    parameters = {

        "C": [
            0.01,
            0.1,
            1,
            10,
            100
        ],

        "solver": [
            "liblinear",
            "lbfgs"
        ],

        "max_iter": [
            100,
            200,
            500,
            1000
        ]

    }

    grid = GridSearchCV(

        LogisticRegression(

            random_state=42

        ),

        parameters,

        cv=5,

        scoring="accuracy",

        n_jobs=-1

    )

    grid.fit(

        X_train,

        y_train

    )

    st.subheader("🎯 Fine Tuning Results")

    st.success("Best Parameters")

    st.write(

        grid.best_params_

    )

    st.info(

        f"Best Cross Validation Accuracy : {grid.best_score_:.4f}"

    )

    # ---------------------------------------
    # Tuned Model
    # ---------------------------------------

    best_model = grid.best_estimator_

    tuned_prediction = best_model.predict(

        X_test

    )

    tuned_accuracy = accuracy_score(

        y_test,

        tuned_prediction

    )

    tuned_precision = precision_score(

        y_test,

        tuned_prediction

    )

    tuned_recall = recall_score(

        y_test,

        tuned_prediction

    )

    tuned_f1 = f1_score(

        y_test,

        tuned_prediction

    )

    # ---------------------------------------
    # Tuned Model Performance
    # ---------------------------------------

    st.subheader("📊 Tuned Model Performance")

    st.write(

        "Accuracy :",

        round(

            tuned_accuracy,

            4

        )

    )

    st.write(

        "Precision :",

        round(

            tuned_precision,

            4

        )

    )

    st.write(

        "Recall :",

        round(

            tuned_recall,

            4

        )

    )

    st.write(

        "F1 Score :",

        round(

            tuned_f1,

            4

        )

    )

    # ---------------------------------------
    # Tuned Confusion Matrix
    # ---------------------------------------

    st.subheader("📌 Tuned Confusion Matrix")

    st.write(

        confusion_matrix(

            y_test,

            tuned_prediction

        )

    )

    # ---------------------------------------
    # Tuned Classification Report
    # ---------------------------------------

    st.subheader("📄 Tuned Classification Report")

    st.text(

        classification_report(

            y_test,

            tuned_prediction

        )

    )

    # ---------------------------------------
    # Final Result
    # ---------------------------------------

    st.success("✅ Logistic Regression Completed Successfully") 