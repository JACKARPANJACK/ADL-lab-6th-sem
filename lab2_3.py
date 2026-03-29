import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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


def extract_numeric(df: pd.DataFrame) -> pd.DataFrame:
	"""Return a sub-table containing only numeric columns."""
	numeric_df = df.select_dtypes(include=[np.number])
	if numeric_df.empty:
		raise ValueError("Dataset contains no numeric columns to analyze.")
	return numeric_df


def plot_correlation_heatmap(corr: pd.DataFrame, title: str = "Correlation Heatmap") -> None:
	"""Render a seaborn heatmap for the provided correlation matrix."""
	plt.figure(figsize=(10, 8))
	sns.heatmap(corr, cmap="coolwarm", annot=False, square=True, cbar_kws={"shrink": 0.8})
	plt.title(title)
	plt.tight_layout()
	plt.show()


def main(feature_subset: Optional[list[str]] = None) -> None:
	base_dir = os.path.dirname(os.path.abspath(__file__))
	df = load_preferred_dataset(base_dir)

	numeric_df = extract_numeric(df)

	if feature_subset:
		missing = [c for c in feature_subset if c not in numeric_df.columns]
		if missing:
			raise ValueError(f"Requested features not found or non-numeric: {missing}")
		numeric_df = numeric_df[feature_subset]

	# Compute correlation matrix
	corr_matrix = numeric_df.corr()
	print("Numeric columns used:", list(numeric_df.columns))
	print("\nCorrelation matrix (head):")
	print(corr_matrix.head())

	# Plot heatmap
	plot_correlation_heatmap(corr_matrix, title="Numeric Feature Correlations")


if __name__ == "__main__":
	# Optionally specify a subset of numeric columns to focus the heatmap, e.g.:
	# main(feature_subset=["danceability", "energy", "valence", "tempo"])
	main()
