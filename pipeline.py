
import os, warnings, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split, GridSearchCV, StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (OneHotEncoder, OrdinalEncoder, StandardScaler,
                                   MinMaxScaler, RobustScaler, FunctionTransformer)
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("figs", exist_ok=True); os.makedirs("results", exist_ok=True)
from matplotlib import font_manager
_avail = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR"] if f in _avail), "DejaVu Sans")
sns.set_theme(style="whitegrid", font=FONT)
plt.rcParams["axes.unicode_minus"] = False

# STEP 1
raw = pd.read_csv("data/titanic.csv")
print("shape:", raw.shape)
import io
_buf = io.StringIO(); raw.info(buf=_buf)
with open("results/data_overview.txt", "w", encoding="utf-8") as f:
    f.write(f">>> print(df.shape)\n{raw.shape}\n\n>>> df.info()\n{_buf.getvalue()}")
raw.dtypes.to_frame("dtype").assign(n_missing=raw.isna().sum(),
    pct_missing=(raw.isna().mean()*100).round(2)).to_csv("results/dtypes_missing.csv")

# STEP 2 EDA
miss = (raw.isna().mean()*100).sort_values(ascending=False)
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(6, 3.2))
sns.barplot(x=miss.values, y=miss.index, ax=ax, color="#4c72b0")
for i, v in enumerate(miss.values): ax.text(v+0.5, i, f"{v:.1f}%", va="center")
ax.set_xlabel("결측 비율 (%)"); ax.set_title("컬럼별 결측치 비율"); ax.set_xlim(0, 100)
plt.tight_layout(); plt.savefig("figs/eda_missing.png", dpi=150); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
sns.histplot(raw["Age"].dropna(), kde=True, ax=axs[0], bins=30); axs[0].set_title("Age 분포")
sns.histplot(raw["Fare"], kde=True, ax=axs[1], bins=40); axs[1].set_title("Fare 분포 (오른쪽 꼬리)")
sns.histplot(np.log1p(raw["Fare"]), kde=True, ax=axs[2], bins=40); axs[2].set_title("log1p(Fare) 분포")
plt.tight_layout(); plt.savefig("figs/eda_hist.png", dpi=150); plt.close()

fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
sns.boxplot(data=raw, y="Age", ax=axs[0]); axs[0].set_title("Age")
sns.boxplot(data=raw, y="Fare", ax=axs[1]); axs[1].set_title("Fare")
sns.boxplot(data=raw, x="Pclass", y="Fare", hue="Survived", ax=axs[2]); axs[2].set_title("Pclass별 Fare (생존 구분)")
plt.tight_layout(); plt.savefig("figs/eda_box.png", dpi=150); plt.close()

def iqr_out(s):
    s = s.dropna(); q1, q3 = s.quantile([.25, .75]); i = q3-q1
    return int(((s < q1-1.5*i) | (s > q3+1.5*i)).sum())
out_tbl = pd.DataFrame({c: {"IQR 이상치 수": iqr_out(raw[c]),
                            "비율(%)": round(iqr_out(raw[c])/raw[c].notna().sum()*100, 1)}
                        for c in ["Age", "SibSp", "Parch", "Fare"]}).T
out_tbl.to_csv("results/outliers.csv"); print(out_tbl)

num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
corr_df = raw[num_cols].copy()
corr_df["Sex(female=1)"] = (raw["Sex"] == "female").astype(int)      # 범주형 Sex를 0/1로 바꿔 포함
corr = corr_df.corr()
corr.to_csv("results/correlation.csv")
fig, ax = plt.subplots(figsize=(6.2, 5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("변수 간 상관관계 (Sex는 female=1)"); plt.tight_layout(); plt.savefig("figs/eda_heatmap.png", dpi=150); plt.close()

# 생존 여부별 나이 분포
fig, ax = plt.subplots(figsize=(6, 3.3))
sns.histplot(data=raw, x="Age", hue="Survived", bins=30, kde=True, stat="density", common_norm=False, ax=ax)
ax.set_title("생존 여부별 Age 분포"); plt.tight_layout(); plt.savefig("figs/eda_age_survived.png", dpi=150); plt.close()

fig, axs = plt.subplots(1, 4, figsize=(14, 3.3))
sns.countplot(data=raw, x="Survived", ax=axs[0]); axs[0].set_title("타깃 분포")
for p in axs[0].patches: axs[0].text(p.get_x()+p.get_width()/2, p.get_height()+5, int(p.get_height()), ha="center")
sns.countplot(data=raw, x="Sex", hue="Survived", ax=axs[1]); axs[1].set_title("성별 × 생존")
sns.countplot(data=raw, x="Pclass", hue="Survived", ax=axs[2]); axs[2].set_title("객실등급 × 생존")
sns.countplot(data=raw, x="Embarked", hue="Survived", ax=axs[3]); axs[3].set_title("승선항 × 생존")
plt.tight_layout(); plt.savefig("figs/eda_count.png", dpi=150); plt.close()

surv = {"survival_rate": raw.Survived.mean(),
        "by_sex": raw.groupby("Sex").Survived.mean().to_dict(),
        "by_pclass": raw.groupby("Pclass").Survived.mean().to_dict()}
print(surv)

# STEP 3 FE
def engineer(df, derived=True):
    d = df.copy()
    d["HasCabin"] = d["Cabin"].notna().astype(int)
    if derived:
        d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
        d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
        d["FarePerPerson"] = d["Fare"] / d["FamilySize"]
        t = d["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
        t = t.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
        d["Title"] = t.where(t.isin(["Mr", "Mrs", "Miss", "Master"]), "Rare")
        d["AgeGroup"] = pd.cut(d["Age"], [0, 12, 18, 35, 60, 120],
                               labels=["Child", "Teen", "YoungAdult", "Adult", "Senior"]).astype(object)
        d["AgeGroup"] = d["AgeGroup"].fillna("Unknown")
    return d

BASE_COLS = ["Pclass", "SibSp", "Parch", "Fare"]            # 결측 없는 원본 수치형
RAW_NUM = ["Age", "Fare", "SibSp", "Parch", "Pclass"]
RAW_CAT = ["Sex", "Embarked"]
DER_NUM = ["FamilySize", "IsAlone", "FarePerPerson", "HasCabin"]
DER_CAT = ["Title", "AgeGroup"]

SCALERS = {"None": None, "Standard": StandardScaler, "MinMax": MinMaxScaler, "Robust": RobustScaler}

def build_pre(impute="median", enc="onehot", scale="Standard", derived=True):
    nums = RAW_NUM + (DER_NUM if derived else [])
    cats = RAW_CAT + (DER_CAT if derived else [])
    ni = SimpleImputer(strategy=impute if impute != "dropna" else "median")
    ci = SimpleImputer(strategy="most_frequent")
    e = (OneHotEncoder(handle_unknown="ignore", sparse_output=False) if enc == "onehot"
         else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ct = ColumnTransformer([("num", ni, nums), ("cat", Pipeline([("imp", ci), ("enc", e)]), cats)],
                           verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    steps = [("pre", ct)]
    if SCALERS[scale] is not None:
        steps.append(("scale", SCALERS[scale]().set_output(transform="pandas")))
    return steps

def get_model(name):
    return {"LogReg": LogisticRegression(max_iter=2000, random_state=SEED),
            "RandForest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
            "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=.9,
                                     colsample_bytree=.9, random_state=SEED, eval_metric="logloss", n_jobs=1),
            "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                       random_state=SEED, verbose=-1, n_jobs=1)}[name]
MODELS = ["LogReg", "RandForest", "XGBoost", "LightGBM"]

def selector(k):
    return ("sel", SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
                                   threshold=-np.inf, max_features=k))

CV = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
SCORING = {"acc": "accuracy", "prec": "precision", "rec": "recall", "f1": "f1", "auc": "roc_auc"}

def run(label, X, y, steps, model_name, sel_k=None, extra=None):
    st = list(steps) + ([selector(sel_k)] if sel_k else []) + [("clf", get_model(model_name))]
    r = cross_validate(Pipeline(st), X, y, cv=CV, scoring=SCORING, return_train_score=True, n_jobs=-1)
    row = {"experiment": label, "model": model_name}
    if extra: row.update(extra)
    for k in SCORING: row[k] = r[f"test_{k}"].mean()
    row["acc_std"] = r["test_acc"].std()
    row["train_acc"] = r["train_acc"].mean(); row["gap"] = row["train_acc"] - row["acc"]
    row["train_auc"] = r["train_auc"].mean(); row["auc_gap"] = row["train_auc"] - row["auc"]
    print(f"{label:28s} {model_name:10s} acc={row['acc']:.4f} auc={row['auc']:.4f} gap={row['gap']:.3f}", flush=True)
    return row

full = engineer(raw, derived=True)
y_full = full["Survived"]; X_full = full.drop(columns=["Survived"])

# hold-out test set (final evaluation only)
Xtr, Xte, ytr, yte = train_test_split(X_full, y_full, test_size=0.2, stratify=y_full, random_state=SEED)

# --- helper: dropna variant (rows with NaN in Age / Embarked removed)
def dropna_data(X, y):
    m = X["Age"].notna() & X["Embarked"].notna()
    return X[m], y[m]

K = 10   # top-N features for selection
rows = []
# 5. 필수 비교 실험표 (Base / Exp-1 / Exp-2 / Exp-3)
for m in MODELS:
    st = [("pre", ColumnTransformer([("pass", "passthrough", BASE_COLS)]))]
    rows.append(run("Base", Xtr, ytr, st, m, extra={"imp": "-", "enc": "-", "scale": "-", "sel": "X", "derived": "X"}))
    for lab, imp, enc, sc, sel in [("Exp-1", "mean", "onehot", "Standard", None),
                                   ("Exp-2", "median", "label", "MinMax", K),
                                   ("Exp-3", "most_frequent", "onehot", "Robust", K)]:
        rows.append(run(lab, Xtr, ytr, build_pre(imp, enc, sc, True), m, sel_k=sel,
                        extra={"imp": imp, "enc": enc, "scale": sc, "sel": "O" if sel else "X", "derived": "O"}))
main = pd.DataFrame(rows); main.to_csv("results/main_experiments.csv", index=False)

# 3-1 결측치 처리 비교
rows = []
for m in MODELS:
    for imp in ["mean", "median", "most_frequent"]:
        rows.append(run(f"impute={imp}", Xtr, ytr, build_pre(imp, "onehot", "Standard"), m, extra={"factor": imp}))
    Xd, yd = dropna_data(Xtr, ytr)
    r = run("impute=dropna", Xd, yd, build_pre("median", "onehot", "Standard"), m, extra={"factor": "dropna"})
    r["n_samples"] = len(Xd); rows.append(r)
pd.DataFrame(rows).to_csv("results/ablation_impute.csv", index=False)

# 3-2 인코딩 비교
rows = []
for m in MODELS:
    for enc in ["onehot", "label"]:
        rows.append(run(f"enc={enc}", Xtr, ytr, build_pre("median", enc, "Standard"), m, extra={"factor": enc}))
pd.DataFrame(rows).to_csv("results/ablation_encoding.csv", index=False)

# 3-3 스케일링 비교
rows = []
for m in MODELS:
    for sc in SCALERS:
        rows.append(run(f"scale={sc}", Xtr, ytr, build_pre("median", "onehot", sc), m, extra={"factor": sc}))
pd.DataFrame(rows).to_csv("results/ablation_scaling.csv", index=False)

#  3-4 파생변수 기여도 (원본 변수 only vs +파생)
rows = []
Xtr_raw = engineer(raw, derived=False).loc[Xtr.index].drop(columns=["Survived"])
for m in MODELS:
    rows.append(run("raw features only", Xtr_raw, ytr, build_pre("median", "onehot", "Standard", False), m, extra={"factor": "원본만"}))
    rows.append(run("+ derived features", Xtr, ytr, build_pre("median", "onehot", "Standard", True), m, extra={"factor": "+파생"}))
pd.DataFrame(rows).to_csv("results/ablation_derived.csv", index=False)

# 개별 파생변수 leave-one-out (RandomForest / LogReg)
def build_custom(drop_feats):
    nums = [c for c in RAW_NUM + DER_NUM if c not in drop_feats]
    cats = [c for c in RAW_CAT + DER_CAT if c not in drop_feats]
    ct = ColumnTransformer([("num", SimpleImputer(strategy="median"), nums),
                            ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                              ("e", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cats)],
                           verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return [("pre", ct), ("scale", StandardScaler().set_output(transform="pandas"))]
rows = []
for m in ["LogReg", "RandForest"]:
    rows.append(run("all derived", Xtr, ytr, build_custom([]), m, extra={"factor": "all"}))
    for f in DER_NUM + DER_CAT:
        rows.append(run(f"drop {f}", Xtr, ytr, build_custom([f]), m, extra={"factor": f}))
pd.DataFrame(rows).to_csv("results/ablation_leave_one_out.csv", index=False)

#STEP 4 Feature selection
pre_steps = build_pre("median", "onehot", "Standard", True)
pre_fit = Pipeline(pre_steps).fit(Xtr, ytr)
Xt = pre_fit.transform(Xtr)
rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1).fit(Xt, ytr)
imp_df = pd.Series(rf.feature_importances_, index=Xt.columns).sort_values(ascending=False)
imp_df.to_csv("results/rf_importance.csv", header=["importance"])
print("n features after OHE:", Xt.shape[1]); print(imp_df.head(12))
top = imp_df.head(20)[::-1]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
colors = ["#c44e52" if i in imp_df.head(K).index else "#9aa5b8" for i in top.index]
ax.barh(top.index, top.values, color=colors)
ax.set_title(f"Random Forest Feature Importance (붉은색 = 상위 {K}개)"); ax.set_xlabel("importance")
plt.tight_layout(); plt.savefig("figs/feat_importance.png", dpi=150); plt.close()

rows = []
for m in MODELS:
    for k in [3, 5, 8, 10, 15, 20, None]:
        rows.append(run(f"top-{k or 'ALL(%d)' % Xt.shape[1]}", Xtr, ytr, pre_steps, m, sel_k=k,
                        extra={"k": k if k else Xt.shape[1], "factor": str(k)}))
sel_df = pd.DataFrame(rows); sel_df.to_csv("results/ablation_selection.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for m in MODELS:
    d = sel_df[sel_df.model == m].sort_values("k")
    axs[0].plot(d.k, d.acc, marker="o", label=m); axs[1].plot(d.k, d.gap, marker="o", label=m)
axs[0].set_title("선택 변수 수(N)별 CV Accuracy"); axs[1].set_title("과적합 지표 (Train acc − CV acc)")
for a in axs: a.set_xlabel("N features"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig("figs/feat_selection_curve.png", dpi=150); plt.close()

# 시각화
piv = main.pivot(index="experiment", columns="model", values="acc").loc[["Base", "Exp-1", "Exp-2", "Exp-3"]]
fig, ax = plt.subplots(figsize=(7, 3.6)); piv.plot.bar(ax=ax, rot=0, width=.8)
ax.set_ylim(0.6, 0.9); ax.set_ylabel("CV Accuracy"); ax.set_title("필수 실험 조합별 정확도"); ax.legend(fontsize=8, ncol=4)
plt.tight_layout(); plt.savefig("figs/main_exp_bar.png", dpi=150); plt.close()

sc = pd.read_csv("results/ablation_scaling.csv", keep_default_na=False).pivot(index="model", columns="factor", values="acc")[list(SCALERS)]
fig, ax = plt.subplots(figsize=(5.5, 3)); sns.heatmap(sc, annot=True, fmt=".4f", cmap="YlGnBu", ax=ax)
ax.set_title("스케일러 × 모델 (CV Accuracy)"); plt.tight_layout(); plt.savefig("figs/scaling_heatmap.png", dpi=150); plt.close()

# 가산점
grids = {
    "LogReg": {"clf__C": [0.1, 1, 10], "sel__max_features": [8, 12, 20]},
    "RandForest": {"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6, 8, None],
                   "clf__min_samples_leaf": [1, 3, 5], "sel__max_features": [8, 12, 20]},
    "XGBoost": {"clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.03, 0.1], "clf__n_estimators": [150, 300],
                "sel__max_features": [8, 12, 20]},
    "LightGBM": {"clf__num_leaves": [7, 15], "clf__learning_rate": [0.03, 0.05], "clf__n_estimators": [150, 300],
                 "sel__max_features": [8, 12, 20]},
}
final_rows, best_models = [], {}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
for m in MODELS:
    pipe = Pipeline(build_pre("median", "onehot", "Standard", True) + [selector(10), ("clf", get_model(m))])
    # default (untuned, no selection) baseline on hold-out
    base = Pipeline(build_pre("median", "onehot", "Standard", True) + [("clf", get_model(m))]).fit(Xtr, ytr)
    gs = GridSearchCV(pipe, grids[m], cv=skf, scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
    best_models[m] = gs.best_estimator_
    for tag, est in [("untuned (no selection)", base), ("GridSearchCV tuned", gs.best_estimator_)]:
        p = est.predict(Xte); pr = est.predict_proba(Xte)[:, 1]
        final_rows.append({"model": m, "setting": tag, "acc": accuracy_score(yte, p), "prec": precision_score(yte, p),
                           "rec": recall_score(yte, p), "f1": f1_score(yte, p), "auc": roc_auc_score(yte, pr),
                           "cv_auc": gs.best_score_ if "Grid" in tag else np.nan,
                           "best_params": json.dumps({k: (v if not isinstance(v, np.generic) else v.item())
                                                      for k, v in gs.best_params_.items()}) if "Grid" in tag else ""})
    print(m, gs.best_params_, round(gs.best_score_, 4), flush=True)
pd.DataFrame(final_rows).to_csv("results/final_holdout.csv", index=False)

# ===== 최종 모델 선택 / 혼동 행렬 / 모델 저장 + 메타데이터
# 선택 기준: GridSearchCV의 CV ROC-AUC가 가장 높은 모델 (hold-out은 선택에 쓰지 않고 마지막에 한 번만 보고)
import joblib, sklearn, platform
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
tuned = [r for r in final_rows if r["setting"] == "GridSearchCV tuned"]
champ = max(tuned, key=lambda r: r["cv_auc"])
champ_name = champ["model"]; champ_est = best_models[champ_name]
pred = champ_est.predict(Xte)
cm = confusion_matrix(yte, pred)
pd.DataFrame(cm, index=["실제 사망", "실제 생존"], columns=["예측 사망", "예측 생존"]).to_csv("results/confusion_matrix.csv")
fig, ax = plt.subplots(figsize=(4.2, 3.6))
ConfusionMatrixDisplay(cm, display_labels=["사망(0)", "생존(1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"혼동 행렬 — {champ_name} (hold-out {len(yte)}명)"); ax.grid(False)
plt.tight_layout(); plt.savefig("figs/confusion_matrix.png", dpi=150); plt.close()
os.makedirs("models", exist_ok=True)
joblib.dump(champ_est, "models/best_pipeline.joblib")
meta_model = {
    "model": champ_name, "selection_rule": "highest GridSearchCV ROC-AUC (5-fold) on training set",
    "best_params": json.loads(champ["best_params"]), "cv_roc_auc": champ["cv_auc"],
    "holdout": {k: champ[k] for k in ["acc", "prec", "rec", "f1", "auc"]},
    "confusion_matrix [[TN, FP], [FN, TP]]": cm.tolist(),
    "preprocessing": "median impute -> One-Hot -> StandardScaler -> RF top-k feature selection (inside pipeline)",
    "derived_features": ["FamilySize", "IsAlone", "FarePerPerson", "Title", "AgeGroup", "HasCabin"],
    "seed": SEED, "train_rows": int(len(Xtr)), "test_rows": int(len(Xte)), "data": "data/titanic.csv (Kaggle train.csv)",
    "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
}
json.dump(meta_model, open("models/metadata.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=float)
print("champion:", champ_name, round(champ["cv_auc"], 4), "holdout acc", round(champ["acc"], 4), flush=True)

# SHAP (tuned XGBoost)
import shap
bm = best_models["XGBoost"]
_pre = bm[:-2].transform(Xte)
_mask = bm.named_steps["sel"].get_support()
Xp = pd.DataFrame(np.asarray(bm[:-1].transform(Xte)), columns=_pre.columns[_mask])
expl = shap.TreeExplainer(bm.named_steps["clf"])
sv = expl.shap_values(Xp)
plt.figure(); shap.summary_plot(sv, Xp, show=False, plot_size=(7, 4.5))
plt.title("SHAP Summary (tuned XGBoost, hold-out)"); plt.tight_layout(); plt.savefig("figs/shap_summary.png", dpi=150); plt.close()
plt.figure(); shap.summary_plot(sv, Xp, plot_type="bar", show=False, plot_size=(7, 4))
plt.tight_layout(); plt.savefig("figs/shap_bar.png", dpi=150); plt.close()
pd.Series(np.abs(sv).mean(0), index=Xp.columns).sort_values(ascending=False).to_csv("results/shap_mean_abs.csv", header=["mean_abs_shap"])

# AutoML 비교 (FLAML) 
# 재현성을 위해 시간 제한 대신 반복 횟수(max_iter)를 고정
try:
    from flaml import AutoML
    _raw_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    _fe_cols = _raw_cols + ["HasCabin", "FamilySize", "IsAlone", "FarePerPerson", "Title", "AgeGroup"]
    def _cat(X):
        X = X.copy()
        for c in X.columns:
            if X[c].dtype == object or str(X[c].dtype).startswith("str"): X[c] = X[c].astype("category")
        return X
    auto_rows = []
    for name, cols in [("AutoML-원본 변수", _raw_cols), ("AutoML-FE 변수(파생 포함)", _fe_cols)]:
        am = AutoML()
        am.fit(_cat(Xtr[cols]), ytr, task="classification", metric="roc_auc", eval_method="cv", n_splits=5,
               estimator_list=["lgbm", "xgboost", "rf", "extra_tree", "lrl1"], max_iter=100, time_budget=-1,
               seed=SEED, n_jobs=1, verbose=0)
        p = am.predict(_cat(Xte[cols])); pr = am.predict_proba(_cat(Xte[cols]))[:, 1]
        auto_rows.append({"setting": name, "n_features": len(cols), "best_model": am.best_estimator, "cv_auc": 1 - am.best_loss,
                          "acc": accuracy_score(yte, p), "prec": precision_score(yte, p), "rec": recall_score(yte, p),
                          "f1": f1_score(yte, p), "auc": roc_auc_score(yte, pr),
                          "best_config": json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else v))
                                                     for k, v in am.best_config.items()})})
        print(name, am.best_estimator, round(1 - am.best_loss, 4), "holdout acc", round(accuracy_score(yte, p), 4), flush=True)
    pd.DataFrame(auto_rows).to_csv("results/automl_holdout.csv", index=False)
except ImportError:
    print("flaml이 설치되어 있지 않아 AutoML 비교를 건너뜁니다 (pip install flaml)")

json.dump({"shape": list(raw.shape), "n_features_ohe": int(Xt.shape[1]), "K": K,
           "train_n": len(Xtr), "test_n": len(Xte), **{k: (v if not isinstance(v, np.generic) else v.item()) for k, v in surv.items() if k == "survival_rate"},
           "by_sex": surv["by_sex"], "by_pclass": {str(k): v for k, v in surv["by_pclass"].items()}},
          open("results/meta.json", "w"), ensure_ascii=False)
print("DONE")
