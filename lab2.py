import os
from typing import Callable, Optional

import numpy as np
import pandas as pd

def load_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    
    data = pd.read_csv(file_path)
    return data 

def save_data(data, file_path):             
    data.to_csv(file_path, index=False) 


def render_progress(step: int, total: int, label: str) -> None:
    """Simple ASCII progress bar widget for console output."""
    bar_len = 20
    filled = int(bar_len * step / total)
    bar = "#" * filled + "-" * (bar_len - filled)
    percent = int(100 * step / total)
    print(f"[{bar}] {percent:3d}% {label}")


def process_data(df: pd.DataFrame, progress_cb: Optional[Callable[[str], None]] = None) -> pd.DataFrame:
    # Separate numeric and categorical columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    # 1) Handle missing values
    # Numeric: fill with mean
    if numeric_cols:
        numeric_means = df[numeric_cols].mean()
        df[numeric_cols] = df[numeric_cols].fillna(numeric_means)

    # Categorical: fill with mode (most frequent). If multiple modes, take first.
    for col in categorical_cols:
        if df[col].isna().any():
            mode_values = df[col].mode(dropna=True)
            if len(mode_values) > 0:
                df[col] = df[col].fillna(mode_values.iloc[0])
            else:
                # If no mode (e.g., all NaN), fill with placeholder
                df[col] = df[col].fillna("Unknown")
    if progress_cb:
        progress_cb("Handled missing values")

    # 2) Encode categorical values using one-hot encoding
    if categorical_cols:
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    if progress_cb:
        progress_cb("Encoded categorical values")

    # 3) Normalize numerical features using z-score (mean=0, std=1)
    # Recompute numeric columns after encoding (some may have been removed)
    numeric_cols_processed = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols_processed:
        means = df[numeric_cols_processed].mean()
        stds = df[numeric_cols_processed].std(ddof=0)  # population std to avoid NaNs on single value columns
        # Avoid division by zero: replace 0 std with 1
        stds_replaced = stds.replace(0, 1)
        df[numeric_cols_processed] = (df[numeric_cols_processed] - means) / stds_replaced
    if progress_cb:
        progress_cb("Normalized numerical features")

    return df


def main():
    # Choose an existing dataset from the workspace
    # Prefer Spotify dataset if available; fall back to track_data_final.csv
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_candidates = [
        os.path.join(base_dir, "Reference dataset", "spotify_data clean.csv"),
        os.path.join(base_dir, "Reference dataset", "track_data_final.csv"),
    ]

    input_path = None
    for candidate in dataset_candidates:
        if os.path.exists(candidate):
            input_path = candidate
            break

    if input_path is None:
        raise FileNotFoundError(
            "No dataset found. Place a CSV in 'Reference dataset/' named 'spotify_data clean.csv' or 'track_data_final.csv'."
        )

    total_steps = 5  # load, missing, encode, normalize, save
    current_step = 0

    def tick(label: str) -> None:
        nonlocal current_step
        current_step += 1
        render_progress(current_step, total_steps, label)

    print(f"Loading dataset from: {input_path}")
    df = load_data(input_path)
    tick("Loaded dataset")

    # Show quick overview before processing
    print("\nInitial shape:", df.shape)
    print("Initial missing values per column (top 10):")
    print(df.isna().sum().sort_values(ascending=False).head(10))

    processed_df = process_data(df.copy(), progress_cb=tick)

    print("\nProcessed shape:", processed_df.shape)
    print("Sample of processed data:")
    print(processed_df.head(5))

    # Save processed output next to source
    output_path = os.path.join(base_dir, "Reference dataset", "processed_output.csv")
    save_data(processed_df, output_path)
    tick("Saved processed dataset")
    print(f"\nProcessed dataset saved to: {output_path}")


if __name__ == "__main__":
    main()


