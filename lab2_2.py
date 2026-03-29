import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_preferred_dataset(base_dir: str) -> pd.DataFrame:
	"""Load processed dataset if present; otherwise fall back to raw candidates."""
	processed = os.path.join(base_dir, "Reference dataset", "processed_output.csv")
	raw_candidates = [
		os.path.join(base_dir, "Reference dataset", "spotify_data clean.csv"),
		os.path.join(base_dir, "Reference dataset", "track_data_final.csv"),
	]

	if os.path.exists(processed):
		print(f"Loading processed data from: {processed}")
		return pd.read_csv(processed)

	for path in raw_candidates:
		if os.path.exists(path):
			print(f"Loading raw data from: {path}")
			return pd.read_csv(path)

	raise FileNotFoundError("No dataset found. Please place a CSV in 'Reference dataset/'.")


def choose_feature(df: pd.DataFrame, feature_name: Optional[str] = None) -> str:
	"""Return a numeric feature to plot; prefer user choice else the first numeric column."""
	numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
	if not numeric_cols:
		raise ValueError("No numeric columns available to plot a histogram.")

	if feature_name:
		if feature_name not in df.columns:
			raise ValueError(f"Requested feature '{feature_name}' not found in dataframe.")
		if feature_name not in numeric_cols:
			raise ValueError(f"Requested feature '{feature_name}' is not numeric; cannot plot histogram.")
		return feature_name

	# Default to the first numeric column for convenience
	return numeric_cols[0]


def plot_distribution(df: pd.DataFrame, feature: str) -> None:
	"""Plot and show histogram for the specified feature."""
	series = df[feature].dropna()
	if series.empty:
		raise ValueError(f"Feature '{feature}' has no data to plot after dropping NaNs.")

	plt.figure(figsize=(8, 4.5))
	plt.hist(series, bins=30, color="steelblue", edgecolor="black", alpha=0.8)
	plt.title(f"Distribution of {feature}")
	plt.xlabel(feature)
	plt.ylabel("Frequency")
	plt.grid(axis="y", alpha=0.3)
	plt.tight_layout()
	plt.show()


def main():
	base_dir = os.path.dirname(os.path.abspath(__file__))

	# Set to a column name to force plotting a specific feature; leave None to auto-pick first numeric
	feature_name: Optional[str] = None

	df = load_preferred_dataset(base_dir)
	feature = choose_feature(df, feature_name)
	print(f"Plotting histogram for feature: {feature}")
	plot_distribution(df, feature)


if __name__ == "__main__":
	main()
