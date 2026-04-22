import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc,
    f1_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/creditcard.csv")

fraud_df = df[df["Class"] == 1]
normal_df = df[df["Class"] == 0].sample(20000, random_state=42)
df = pd.concat([normal_df, fraud_df]).sample(frac=1, random_state=42)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

logistic_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

random_forest_model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

logistic_model.fit(X_train, y_train)
random_forest_model.fit(X_train, y_train)

y_pred_log = logistic_model.predict(X_test)
y_prob_log = logistic_model.predict_proba(X_test)[:, 1]
roc_auc_log = roc_auc_score(y_test, y_prob_log)
precision_vals_log, recall_vals_log, _ = precision_recall_curve(y_test, y_prob_log)
pr_auc_log = auc(recall_vals_log, precision_vals_log)

y_pred_rf = random_forest_model.predict(X_test)
y_prob_rf = random_forest_model.predict_proba(X_test)[:, 1]
roc_auc_rf = roc_auc_score(y_test, y_prob_rf)
precision_vals_rf, recall_vals_rf, _ = precision_recall_curve(y_test, y_prob_rf)
pr_auc_rf = auc(recall_vals_rf, precision_vals_rf)


def print_results(model_name, y_true, y_pred, roc_auc, pr_auc):
    print(f"\n===== {model_name} =====")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    print("ROC-AUC Score:")
    print(roc_auc)

    print("PR-AUC Score:")
    print(pr_auc)


print_results("Logistic Regression", y_test, y_pred_log, roc_auc_log, pr_auc_log)
print_results("Random Forest", y_test, y_pred_rf, roc_auc_rf, pr_auc_rf)

f1_log = f1_score(y_test, y_pred_log, zero_division=0)
f1_rf = f1_score(y_test, y_pred_rf, zero_division=0)

if f1_rf > f1_log:
    best_model_name = "Random Forest"
    best_model = random_forest_model
    best_prob = y_prob_rf
else:
    best_model_name = "Logistic Regression"
    best_model = logistic_model
    best_prob = y_prob_log

print("\n===== Best Model =====")
print("Selected Model:", best_model_name)

print("\n===== Threshold Analysis for Random Forest =====")
thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]

for threshold in thresholds:
    y_pred_threshold = (y_prob_rf >= threshold).astype(int)

    from sklearn.metrics import precision_score, recall_score
    precision = precision_score(y_test, y_pred_threshold, zero_division=0)
    recall = recall_score(y_test, y_pred_threshold, zero_division=0)
    f1 = f1_score(y_test, y_pred_threshold, zero_division=0)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")

sample_index = X_test.sample(1, random_state=42).index[0]
sample_transaction = X_test.loc[[sample_index]]
actual_class = y_test.loc[sample_index]

sample_prediction = best_model.predict(sample_transaction)[0]
sample_probability = best_model.predict_proba(sample_transaction)[0]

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