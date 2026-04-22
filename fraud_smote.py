import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc
)
from imblearn.over_sampling import SMOTE

df = pd.read_csv("data/creditcard.csv")

fraud_df = df[df["Class"] == 1]
normal_df = df[df["Class"] == 0].sample(20000, random_state=42)
df = pd.concat([normal_df, fraud_df]).sample(frac=1, random_state=42)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_smote, y_train_smote)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)

precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
pr_auc = auc(recall_vals, precision_vals)

print("===== Random Forest with SMOTE =====")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

print("ROC-AUC Score:")
print(roc_auc)

print("PR-AUC Score:")
print(pr_auc)

sample_index = X_test.sample(1, random_state=42).index[0]
sample_transaction = X_test.loc[[sample_index]]
actual_class = y_test.loc[sample_index]

sample_prediction = model.predict(sample_transaction)[0]
sample_probability = model.predict_proba(sample_transaction)[0]

is_correct = sample_prediction == actual_class

print("\n===== Random Sample Prediction =====")
print("Selected transaction:")
print(sample_transaction)

print("\nActual Class:", actual_class)
print("Predicted Class:", sample_prediction)
print("Prediction Probabilities [Class 0, Class 1]:", sample_probability)

if is_correct:
    print("Correct Prediction: Yes")
else:
    print("Correct Prediction: No")