import json, joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import *

out = Path("outputs"); out.mkdir(exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(out/f"{name}.png", dpi=130); plt.close()

# 1. Load and clean
df = pd.read_csv("data/german_credit.csv").drop_duplicates()
df["default"] = 1 - df.pop("credit_risk")          # 1 = bad credit
df = df.drop(columns=["personal_status_sex", "foreign_worker"])  # sensitive: not used for lending
# 2. Feature engineering
df["monthly_burden"] = df.amount / df.duration
num = ["duration", "amount", "age", "monthly_burden", "installment_rate", "present_residence", "number_credits", "people_liable"]
cat = [c for c in df.columns if c not in num + ["default"]]

# 3. EDA
sns.countplot(x=df["default"]); plt.title("Class balance (1 = bad)"); save("class_balance")
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for a, c in zip(ax, ["duration", "amount", "age"]): sns.boxplot(data=df, x="default", y=c, ax=a)
save("boxplots")
sns.heatmap(df[num+["default"]].corr(), annot=True, fmt=".2f", cmap="coolwarm"); save("correlation")
df.groupby("status")["default"].mean().plot.barh(title="Bad rate by checking account"); save("bad_rate_status")

# 4. Statistical tests
tests = [[c, "Chi-square", chi2_contingency(pd.crosstab(df[c], df["default"])).pvalue] for c in cat]
tests += [[c, "Mann-Whitney U", mannwhitneyu(df[df["default"]==0][c], df[df["default"]==1][c]).pvalue] for c in num]
tests = pd.DataFrame(tests, columns=["feature", "test", "p_value"]).sort_values("p_value")
tests["significant"] = tests.p_value < 0.05; tests.to_csv(out/"tests.csv", index=False)

# 5. Models
X, y = df[num+cat], df["default"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
pre = ColumnTransformer([
  ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
  ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])
cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
 "Logistic Regression": (LogisticRegression(max_iter=3000), {"m__C": [.1, .3, 1, 3]}),
 "Decision Tree": (DecisionTreeClassifier(random_state=42), {"m__max_depth": [3,4,5,6], "m__min_samples_leaf": [10,25]}),
 "KNN": (KNeighborsClassifier(), {"m__n_neighbors": [11,21,31]}),
 "Random Forest": (RandomForestClassifier(random_state=42), {"m__n_estimators": [300], "m__min_samples_leaf": [2,5]}),
 "Gradient Boosting": (GradientBoostingClassifier(random_state=42), {"m__n_estimators": [100,200], "m__max_depth": [2,3], "m__learning_rate": [.05]})}
fits, rows = {}, []
for name, (m, grid) in models.items():
    g = GridSearchCV(Pipeline([("p", pre), ("m", m)]), grid, cv=cv, scoring="roc_auc").fit(Xtr, ytr)
    fits[name] = g; rows.append({"model": name, "cv_auc": g.best_score_})
best = max(rows, key=lambda r: r["cv_auc"])["model"]     # chosen on CV, not on the test set
# cut-off: approving a bad loan costs 5x rejecting a good one; tuned on training data only
cost = lambda t, p: 5*((p < t) & (ytr == 1)).sum() + ((p >= t) & (ytr == 0)).sum()
oof = cross_val_predict(fits[best].best_estimator_, Xtr, ytr, cv=cv, method="predict_proba")[:,1]
thr = float(min(np.arange(.08, .61, .01), key=lambda t: cost(t, oof)))
for r in rows:
    p = fits[r["model"]].predict_proba(Xte)[:,1]; h = p >= .5
    r.update(test_auc=roc_auc_score(yte,p), accuracy=accuracy_score(yte,h), precision=precision_score(yte,h), recall=recall_score(yte,h), f1=f1_score(yte,h))
    fpr, tpr, _ = roc_curve(yte, p); plt.plot(fpr, tpr, label=r["model"])
plt.plot([0,1],[0,1],"k--"); plt.legend(); plt.xlabel("FPR"); plt.ylabel("TPR"); save("roc")
res = pd.DataFrame(rows).round(3); res.to_csv(out/"model_comparison.csv", index=False)
model = fits[best].best_estimator_
h = model.predict_proba(Xte)[:,1] >= thr
ConfusionMatrixDisplay.from_predictions(yte, h); save("confusion")

# 6. Clustering (customer segments)
Z = StandardScaler().fit_transform(df[["age","amount","duration"]])
df["segment"] = KMeans(3, n_init=10, random_state=42).fit_predict(Z)
df.groupby("segment")[["age","amount","duration","default"]].mean().round(2).to_csv(out/"segments.csv")
sns.scatterplot(data=df, x="duration", y="amount", hue="segment", palette="Set2"); save("segments")
# 7. Association rules: {attribute=value} -> bad credit
rules = []
for c in cat:
    for v, grp in df.groupby(c):
        sup = ((df[c]==v) & (df["default"]==1)).mean(); conf = grp["default"].mean()
        if sup >= .05: rules.append([f"{c} = {v}", sup, conf, conf/df["default"].mean()])
pd.DataFrame(rules, columns=["rule (-> bad)","support","confidence","lift"]).sort_values("lift", ascending=False).head(10).round(3).to_csv(out/"rules.csv", index=False)

joblib.dump({"model": model, "threshold": thr, "num": num, "cat": cat}, out/"model.joblib")
summary = dict(best=best, threshold=round(thr,2), accuracy=accuracy_score(yte,h), precision=precision_score(yte,h), recall=recall_score(yte,h), cm=confusion_matrix(yte,h).tolist())
(out/"summary.json").write_text(json.dumps(summary))
print(res.to_string()); print(summary); print(tests.head(8).to_string())
