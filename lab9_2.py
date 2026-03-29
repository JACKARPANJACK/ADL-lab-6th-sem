import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

csv_path = Path(__file__).resolve().parent / "Reference dataset" / "spotify_data clean.csv"
data = pd.read_csv(csv_path)

data["explicit"] = (
    data["explicit"]
    .astype(str)
    .str.strip()
    .str.upper()
    .map({"TRUE": 1, "FALSE": 0})
)

feature_columns = ["track_popularity", "artist_popularity"]
X = data[feature_columns].apply(pd.to_numeric, errors="coerce")
y = data["explicit"]

valid_rows = X.notna().all(axis=1) & y.notna()
X = X.loc[valid_rows].values
y = y.loc[valid_rows].astype(int).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


svm_classifier = SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=42)
#linear,poly,rbf,sigmoid,precomputed or callable, default=’rbf’.
svm_classifier.fit(X_train_scaled, y_train)

y_pred = svm_classifier.predict(X_test_scaled)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred, target_names=["non-explicit", "explicit"], zero_division=0))

#####################
#Visualizing decision boundary 

def plot_decision_boundary(X, y, model, scaler):
    h = 0.02  # Step size for mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

    # Predict on mesh points
    Z = model.predict(scaler.transform(np.c_[xx.ravel(), yy.ravel()]))
    Z = Z.reshape(xx.shape)

    # Plot decision boundary and data points
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, edgecolors='k')
    plt.xlabel(feature_columns[0])
    plt.ylabel(feature_columns[1])
    plt.title('SVM Decision Boundary on Spotify Dataset')
    plt.show()

plot_decision_boundary(X_train, y_train, svm_classifier, scaler)