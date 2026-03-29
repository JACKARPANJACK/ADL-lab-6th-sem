import matplotlib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

df = pd.read_csv("dataset.csv")
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])
top_genres = df['track_genre'].value_counts().nlargest(10).index
df = df[df['track_genre'].isin(top_genres)]
df = df.drop(columns=['track_id', 'artists', 'album_name', 'track_name'])
df['explicit'] = df['explicit'].astype(int)
le = LabelEncoder()
df['track_genre'] = le.fit_transform(df['track_genre'])

X = df.drop("track_genre", axis=1)
y = df["track_genre"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,random_state=42,stratify=y)

dt = DecisionTreeClassifier(max_depth=12, random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)
print("DT Accuracy:", round(accuracy_score(y_test, dt_pred), 4))
print(classification_report(y_test, dt_pred, zero_division=0))
plt.figure(figsize=(18,8))
plot_tree(dt,
          feature_names=X.columns,
          class_names=le.classes_,
          filled=True,
          max_depth=3)
plt.title("Decision Tree (First 3 Levels)")
plt.show()


rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("RF Accuracy:", round(accuracy_score(y_test, rf_pred), 4))
print(classification_report(y_test, rf_pred, zero_division=0))

importances = rf.feature_importances_
plt.figure(figsize=(10,6))
plt.barh(X.columns, importances)
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.show()