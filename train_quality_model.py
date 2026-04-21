from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


DATA_CANDIDATES = [
    Path(r"d:\my_project\WineQT.csv"),
    Path(r"d:\my_project\wine_quality.csv"),
    Path(r"C:\Users\Yashaswi S\Downloads\WineQT.csv"),
]
MODEL_OUTPUT = Path(r"d:\my_project\WineQT.pkl")


def load_dataset():
    for path in DATA_CANDIDATES:
        if path.exists():
            print(f"Loaded dataset from: {path}")
            return pd.read_csv(path)
    raise FileNotFoundError(
        "WineQT.csv was not found. Put it in d:\\my_project and run this script again."
    )


def main():
    df = load_dataset()

    encoder = LabelEncoder()
    df["quality"] = encoder.fit_transform(df["quality"])

    x = df.drop("quality", axis=1)
    y = df["quality"]

    model = RandomForestClassifier(random_state=42)
    model.fit(x, y)

    joblib.dump(model, MODEL_OUTPUT)
    print(f"Saved quality model to: {MODEL_OUTPUT}")
    print(f"Model features: {list(x.columns)}")
    print(f"Encoded classes: {list(model.classes_)}")


if __name__ == "__main__":
    main()
