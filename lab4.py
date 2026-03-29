import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo
import matplotlib.pyplot as plt

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features.copy()
y = heart_disease.data.targets.copy()

# Convert non-numeric markers to NaN before dropping missing rows
X = X.apply(pd.to_numeric, errors="coerce")
y = y.apply(pd.to_numeric, errors="coerce")

dataset = pd.concat([X, y], axis=1).dropna()
X_clean = dataset.iloc[:, :-1]
target_series = dataset.iloc[:, -1]

y_binary = (target_series > 0).astype(int)
 

def evaluate_feature(feature_name: str) -> None:
	feature_data = X_clean[[feature_name]]
	# Skip features without variation to avoid degenerate models
	if feature_data.nunique().iloc[0] < 2:
		print(f"Skipping feature {feature_name}: not enough variation.")
		return

	X_train, X_test, y_train, y_test = train_test_split(
		feature_data,
		y_binary,
		test_size=0.2,
		random_state=42,
		stratify=y_binary,
	)

	logistic_pipeline = Pipeline(
		[
			("scaler", StandardScaler()),
			("model", LogisticRegression(max_iter=1000)),
		]
	)

	linear_pipeline = Pipeline(
		[
			("scaler", StandardScaler()),
			("model", LinearRegression()),
		]
	)

	logistic_pipeline.fit(X_train, y_train)
	linear_pipeline.fit(X_train, y_train)

	logistic_probs = logistic_pipeline.predict_proba(X_test)[:, 1]
	linear_preds = linear_pipeline.predict(X_test)

	logistic_preds = (logistic_probs >= 0.5).astype(int)
	linear_class_preds = (linear_preds >= 0.5).astype(int)

	logistic_rmse = mean_squared_error(y_test, logistic_probs) ** 0.5
	linear_rmse = mean_squared_error(y_test, linear_preds) ** 0.5

	logistic_cm = confusion_matrix(y_test, logistic_preds)
	linear_cm = confusion_matrix(y_test, linear_class_preds)

	print(f"\nFeature: {feature_name}")
	print(f"Logistic Regression RMSE: {logistic_rmse:.4f}")
	print(f"Linear Regression RMSE: {linear_rmse:.4f}")
	print("Logistic Regression Confusion Matrix:")
	print(logistic_cm)
	print("Linear Regression Confusion Matrix:")
	print(linear_cm)

	y_test_series = y_test.reset_index(drop=True)

	fig, axes = plt.subplots(1, 2, figsize=(12, 5))
	fig.suptitle(f"Actual vs Predicted for {feature_name}")

	axes[0].plot(y_test_series.index, y_test_series, "o", label="Actual", alpha=0.7)
	axes[0].plot(y_test_series.index, logistic_probs, "x", label="Predicted", alpha=0.7)
	axes[0].set_title("Logistic Regression")
	axes[0].set_xlabel("Sample Index")
	axes[0].set_ylabel("Value")
	axes[0].legend()

	axes[1].plot(y_test_series.index, y_test_series, "o", label="Actual", alpha=0.7)
	axes[1].plot(y_test_series.index, linear_preds, "x", label="Predicted", alpha=0.7)
	axes[1].set_title("Linear Regression")
	axes[1].set_xlabel("Sample Index")
	axes[1].set_ylabel("Value")
	axes[1].legend()

	plt.tight_layout()
	plt.show()


for feature in X_clean.columns:
	evaluate_feature(feature)