import pathlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main() -> None:
    data_dir = pathlib.Path(__file__).resolve().parent
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    target = "SalePrice"
    if target not in train_df.columns:
        raise ValueError(f"Expected target column '{target}' in {train_path}")

    X = train_df.drop(columns=[target])
    y = train_df[target]

    numeric_features = X.select_dtypes(include=[np.number]).columns
    categorical_features = X.select_dtypes(exclude=[np.number]).columns

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    model = LinearRegression()
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_valid)
    rmse = mean_squared_error(y_valid, preds, squared=False)
    print(f"Validation RMSE: {rmse:.2f}")

    pipeline.fit(X, y)
    test_preds = pipeline.predict(test_df)

    submission = pd.DataFrame(
        {
            "Id": test_df["Id"],
            target: test_preds,
        }
    )
    submission_path = data_dir / "submission_linear_regression.csv"
    submission.to_csv(submission_path, index=False)
    print(f"Wrote submission to {submission_path}")


if __name__ == "__main__":
    main()
