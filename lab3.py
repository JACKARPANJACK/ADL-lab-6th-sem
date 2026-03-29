import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATASET_CANDIDATES = [
    Path("Reference dataset") / "spotify_data clean.csv",
    Path("Reference dataset") / "track_data_final.csv",
]

DANCE_KEYWORDS = [
    "dance",
    "party",
    "club",
    "groove",
    "moves",
]
ENERGY_KEYWORDS = [
    "energy",
    "fire",
    "beat",
    "fast",
    "rush",
]

FEATURE_COLUMNS = [
    "track_popularity",
    "artist_popularity",
    "artist_followers_log",
    "track_duration_min",
    "is_explicit",
    "genre_dance_flag",
    "name_dance_flag",
]
TARGET_COLUMNS = ["danceability", "energy"]


def select_dataset(base_dir: str) -> Path:
    for relative in DATASET_CANDIDATES:
        candidate = Path(base_dir) / relative
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find any of the expected Spotify dataset files in Reference dataset/."
    )


def load_data(dataset_path: Path) -> pd.DataFrame:
    return pd.read_csv(dataset_path, encoding="utf-8", low_memory=False)


def parse_explicit(value) -> int:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return 1
        if normalized in {"false", "no", "0"}:
            return 0
    return int(bool(value))


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    numeric_columns = [
        "track_popularity",
        "artist_popularity",
        "artist_followers",
        "track_duration_min",
    ]
    df[numeric_columns] = df[numeric_columns].apply(
        lambda col: pd.to_numeric(col, errors="coerce").fillna(0)
    )
    df["artist_genres"] = df["artist_genres"].fillna("")
    df["track_name"] = df["track_name"].fillna("")
    df["artist_name"] = df["artist_name"].fillna("")
    df["album_name"] = df["album_name"].fillna("")
    df["is_explicit"] = df["explicit"].apply(parse_explicit)
    df["genre_dance_flag"] = (
        df["artist_genres"].str.contains("dance", case=False, na=False).astype(int)
    )
    df["name_dance_flag"] = (
        df["track_name"].str.contains("dance", case=False, na=False).astype(int)
    )
    df["artist_followers_log"] = np.log1p(df["artist_followers"])
    return df


def keyword_score(series: pd.Series, keywords: list[str]) -> pd.Series:
    if not keywords:
        return pd.Series(0.0, index=series.index)
    lower = series.fillna("").astype(str).str.lower()
    keyword_set = [kw.lower() for kw in keywords]
    return lower.apply(lambda text: sum(kw in text for kw in keyword_set) / len(keyword_set))


def synthesize_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    text_series = (
        df["track_name"]
        + " "
        + df["artist_name"]
        + " "
        + df["album_name"]
        + " "
        + df["artist_genres"]
    )
    dance_score = keyword_score(text_series, DANCE_KEYWORDS)
    energy_score = keyword_score(text_series, ENERGY_KEYWORDS)
    duration_range = max(df["track_duration_min"].max(), 1)
    duration_scaled = df["track_duration_min"] / duration_range
    df["danceability"] = np.clip(
        0.3
        + 0.25 * (df["track_popularity"] / 100)
        + 0.15 * (df["artist_popularity"] / 100)
        + 0.2 * df["genre_dance_flag"]
        + 0.1 * df["name_dance_flag"]
        + 0.25 * dance_score
        - 0.1 * duration_scaled,
        0,
        1,
    )
    df["energy"] = np.clip(
        0.25
        + 0.3 * (df["track_popularity"] / 100)
        + 0.25 * (df["artist_popularity"] / 100)
        + 0.1 * df["is_explicit"]
        + 0.15 * energy_score
        + 0.1 * (1 - duration_scaled)
        + 0.1 * df["genre_dance_flag"],
        0,
        1,
    )
    return df


def prepare_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLUMNS].copy()


def evaluate_target(
    features: pd.DataFrame, target_series: pd.Series, target_name: str
) -> tuple[dict, pd.DataFrame]:
    valid = features.notna().all(axis=1) & target_series.notna()
    X = features.loc[valid]
    y = target_series.loc[valid]
    if X.shape[0] < 5:
        raise ValueError("Not enough valid rows to train a regression model")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "coefficients": model.coef_.tolist(),
        "intercept": float(model.intercept_),
    }
    sample_df = pd.DataFrame(
        {"actual": y_test, "predicted": predictions}
    ).assign(error=lambda df: df["predicted"] - df["actual"])[:5]
    return metrics, sample_df


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = select_dataset(base_dir)
    print(f"Loading Spotify dataset from: {dataset_path}")
    df = load_data(dataset_path)
    df = preprocess_data(df)
    df = synthesize_targets(df)
    feature_matrix = prepare_feature_matrix(df)
    for target in TARGET_COLUMNS:
        print(f"\nTraining linear regression model for '{target}'")
        metrics, sample = evaluate_target(feature_matrix, df[target], target)
        print(f"RMSE: {metrics['rmse']:.4f}   R^2: {metrics['r2']:.4f}")
        print("Coefficients:")
        for column, coefficient in zip(FEATURE_COLUMNS, metrics["coefficients"]):
            print(f"  {column}: {coefficient:.4f}")
        print(f"Intercept: {metrics['intercept']:.4f}")
        print("Sample predictions:")
        print(sample.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    

