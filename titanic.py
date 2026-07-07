import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# STEP 1: Load Titanic dataset
print("Loading Titanic dataset...")
data = sns.load_dataset('titanic')

# STEP 2: Data Cleaning
data = data[['survived', 'pclass', 'sex', 'age', 'fare', 'sibsp', 'parch']]
data['age'] = data['age'].fillna(data['age'].median())
data['sex'] = data['sex'].map({'male': 0, 'female': 1})
data = data.dropna()

# STEP 3: Features and Target
X = data.drop('survived', axis=1)
y = data['survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# STEP 4: Train Models
print("\nTraining models...\n")

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
log_acc = accuracy_score(y_test, log_pred)

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)

# STEP 5: Results
print("===== MODEL COMPARISON (Accuracy) =====")
print(f"Logistic Regression: {log_acc:.3f}")
print(f"Decision Tree: {dt_acc:.3f}")
print(f"Random Forest: {rf_acc:.3f}")

# STEP 6: Feature Importance (Random Forest)
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n===== FEATURE IMPORTANCE =====")
print(importance)

# STEP 7: Visualize
plt.figure(figsize=(8,5))
plt.barh(importance['Feature'], importance['Importance'], color='teal')
plt.xlabel('Importance')
plt.title('Feature Importance - Titanic Survival Prediction')
plt.gca().invert_yaxis()
plt.savefig('feature_importance.png')
print("\nChart saved as feature_importance.png")
plt.show()