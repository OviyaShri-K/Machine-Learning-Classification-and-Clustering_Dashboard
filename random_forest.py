import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


def run():

    st.title("🌲 Random Forest")

    try:

        data = pd.read_csv(
            "datasets/train.csv"
        )

    except FileNotFoundError:

        st.error(
            "❌ datasets/train.csv not found."
        )

        return

    # ==================================
    # Dataset Preview
    # ==================================

    st.subheader(
        "📄 Dataset Preview"
    )

    st.dataframe(
        data.head()
    )

    # ==================================
    # Preprocessing
    # ==================================

    dataset = data.copy()

    dataset.drop(
        [
            "PassengerId",
            "Name",
            "Ticket",
            "Cabin"
        ],
        axis=1,
        inplace=True
    )

    dataset["Age"] = dataset["Age"].fillna(
        dataset["Age"].median()
    )

    dataset["Fare"] = dataset["Fare"].fillna(
        dataset["Fare"].median()
    )

    dataset["Embarked"] = dataset["Embarked"].fillna(
        dataset["Embarked"].mode()[0]
    )

    le_sex = LabelEncoder()
    le_embarked = LabelEncoder()

    dataset["Sex"] = le_sex.fit_transform(
        dataset["Sex"]
    )

    dataset["Embarked"] = le_embarked.fit_transform(
        dataset["Embarked"]
    )

    X = dataset.drop(
        "Survived",
        axis=1
    )

    y = dataset["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # ==================================
    # Model Training
    # ==================================

    model = RandomForestClassifier(
        n_estimators=100,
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

    st.success(
        "✅ Model Trained Successfully"
    )

    # ==================================
    # User Input
    # ==================================

    st.subheader(
        "📝 Passenger Details"
    )

    col1, col2 = st.columns(2)

    with col1:

        pclass = st.selectbox(
            "Passenger Class",
            [1, 2, 3]
        )

        sex = st.selectbox(
            "Gender",
            ["male", "female"]
        )

        age = st.slider(
            "Age",
            1,
            80,
            25
        )

        sibsp = st.number_input(
            "Siblings / Spouse",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:

        parch = st.number_input(
            "Parents / Children",
            min_value=0,
            max_value=10,
            value=0
        )

        fare = st.number_input(
            "Fare",
            min_value=0.0,
            value=50.0
        )

        embarked = st.selectbox(
            "Embarked",
            ["C", "Q", "S"]
        )

    # ==================================
    # Prediction
    # ==================================

    if st.button(
        "🌲 Predict Passenger"
    ):

        user_data = pd.DataFrame({

            "Pclass": [pclass],

            "Sex": [
                le_sex.transform(
                    [sex]
                )[0]
            ],

            "Age": [age],

            "SibSp": [sibsp],

            "Parch": [parch],

            "Fare": [fare],

            "Embarked": [
                le_embarked.transform(
                    [embarked]
                )[0]
            ]

        })

        prediction = model.predict(
            user_data
        )[0]

        probability = model.predict_proba(
            user_data
        )[0]

        survive_prob = round(
            probability[1] * 100,
            2
        )

        not_survive_prob = round(
            probability[0] * 100,
            2
        )

        st.subheader(
            "🌳 Random Forest Voting Result"
        )

        st.metric(
            "🌲 Trees Participated",
            "100"
        )

        st.metric(
            "👍 Positive Votes",
            int(round(survive_prob))
        )

        st.metric(
            "👎 Negative Votes",
            int(round(not_survive_prob))
        )

        st.metric(
            "🎯 Voting Confidence",
            f"{max(survive_prob, not_survive_prob)}%"
        )

        if prediction == 1:

            st.success(
                "✅ Passenger Will Survive"
            )

        else:

            st.error(
                "❌ Passenger Will Not Survive"
            )

    # ==================================
    # Performance
    # ==================================

    st.markdown("---")

    st.subheader(
        "📊 Model Performance"
    )

    st.write(
        "Accuracy :",
        round(
            accuracy * 100,
            2
        ),
        "%"
    )

    st.subheader(
        "📉 Confusion Matrix"
    )

    st.write(
        confusion_matrix(
            y_test,
            y_pred
        )
    )

    st.subheader(
        "📄 Classification Report"
    )

    st.text(
        classification_report(
            y_test,
            y_pred
        )
    )

    # ==================================
    # Fine Tuning
    # ==================================

    st.subheader(
        "⚙️ Fine Tuning"
    )

    parameters = {

        "n_estimators": [
            50,
            100,
            200
        ],

        "max_depth": [
            3,
            5,
            10,
            None
        ]

    }

    grid = GridSearchCV(

        RandomForestClassifier(
            random_state=42
        ),

        parameters,

        cv=5,

        scoring="accuracy"

    )

    grid.fit(
        X_train,
        y_train
    )

    st.write(
        "Best Parameters :",
        grid.best_params_
    )

    st.write(
        "Best Cross Validation Score :",
        round(
            grid.best_score_ * 100,
            2
        ),
        "%"
    )

    best_model = grid.best_estimator_

    tuned_pred = best_model.predict(
        X_test
    )

    tuned_accuracy = accuracy_score(
        y_test,
        tuned_pred
    )

    st.subheader(
        "🏆 Tuned Model Accuracy"
    )

    st.success(
        f"{round(tuned_accuracy * 100, 2)} %"
    )

    st.success(
        "✅ Random Forest Completed Successfully"
    )