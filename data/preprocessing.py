import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:

    def __init__(self, file_path):
        self.df = pd.read_csv(file_path)
        self.scaler = StandardScaler()

    def remove_unnecessary_columns(self):
        columns = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
        self.df.drop(columns=columns, inplace=True)

    def separate_features_target(self):
        X = self.df.drop(columns=["Machine failure"])
        y = self.df["Machine failure"]

        return X, y

    def encode_categorical_features(self, X):
        return pd.get_dummies(X, columns=["Type"], dtype=int)

    def split_data(self, X, y):
        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    def normalize_features(self, X_train, X_test):
        numerical_columns = [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        X_train = X_train.copy()
        X_test = X_test.copy()

        X_train[numerical_columns] = self.scaler.fit_transform(X_train[numerical_columns])
        X_test[numerical_columns] = self.scaler.transform(X_test[numerical_columns])

        return X_train, X_test

    def preprocess(self):
        self.remove_unnecessary_columns()
        X, y = self.separate_features_target()
        X = self.encode_categorical_features(X)

        X_train, X_test, y_train, y_test = self.split_data(X, y)

        X_test_fuzzy = X_test[["Tool wear [min]"]].copy()

        X_test_fuzzy["Temperature difference"] = (
                X_test["Process temperature [K]"]
                - X_test["Air temperature [K]"]
        )

        X_train, X_test = self.normalize_features(X_train, X_test)

        return X_train, X_test, y_train, y_test, X_test_fuzzy