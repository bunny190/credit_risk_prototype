"""Train, compare and evaluate credit-risk classifiers; save the best one."""
import json, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "risky"
df = pd.read_csv("data/applicants.csv")
X, y = df.drop(columns=TARGET), df[TARGET]
cat = X.select_dtypes(exclude="number").columns.tolist()
num = [c for c in X.columns if c not in cat]

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                            class_weight="balanced", n_jobs=-1, random_state=0),
    "Gradient Boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06,
                                                        class_weight="balanced", random_state=0),
}
pipes = {n: Pipeline([("pre", pre), ("clf", m)]) for n, m in models.items()}

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=1)

print("5-fold CV ROC-AUC on training set:")
cv_scores = {}
for n, p in pipes.items():
    s = cross_val_score(p, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_scores[n] = float(s.mean()); print(f"  {n:22s} {s.mean():.4f} +/- {s.std():.4f}")

best = max(cv_scores, key=cv_scores.get)
for n, p in pipes.items(): p.fit(X_tr, y_tr)
pipe = pipes[best]
proba = pipe.predict_proba(X_te)[:, 1]

prec, rec, thr = precision_recall_curve(y_te, proba)
f1 = 2 * prec * rec / (prec + rec + 1e-12)
threshold = float(thr[np.argmax(f1[:-1])])
pred = (proba >= threshold).astype(int)

auc = roc_auc_score(y_te, proba)
print(f"\nBest model: {best} | Test ROC-AUC {auc:.4f} | threshold {threshold:.2f} | F1 {f1_score(y_te, pred):.3f}")
print(classification_report(y_te, pred, target_names=["safe", "risky"]))
cm = confusion_matrix(y_te, pred); print("Confusion matrix [[TN FP],[FN TP]]:\n", cm)

imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
imp_s = pd.Series(imp.importances_mean, index=X.columns).sort_values()
print("\nTop drivers:", list(imp_s[::-1].index[:5]))

fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
for n, p in pipes.items():
    RocCurveDisplay.from_predictions(y_te, p.predict_proba(X_te)[:, 1], name=n, ax=ax[0])
ax[0].plot([0, 1], [0, 1], "k--", lw=.7); ax[0].set_title("ROC curves (test set)")
ax[1].imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm): ax[1].text(j, i, v, ha="center", va="center", fontsize=14)
ax[1].set_xticks([0, 1], ["safe", "risky"]); ax[1].set_yticks([0, 1], ["safe", "risky"])
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Actual"); ax[1].set_title(f"Confusion matrix - {best}")
imp_s.plot.barh(ax=ax[2]); ax[2].set_title("Permutation importance (drop in AUC)")
plt.tight_layout(); plt.savefig("reports/evaluation.png", dpi=130)

joblib.dump({"pipeline": pipe, "threshold": threshold, "features": X.columns.tolist()}, "models/credit_model.joblib")
json.dump({"best_model": best, "cv_auc": cv_scores, "test_auc": float(auc), "threshold": threshold,
           "feature_importance": {k: float(v) for k, v in imp_s[::-1].items()}}, open("reports/metrics.json", "w"), indent=2)
