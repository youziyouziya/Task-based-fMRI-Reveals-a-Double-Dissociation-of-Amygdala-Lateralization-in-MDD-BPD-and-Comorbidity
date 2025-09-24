import pandas as pd
import numpy as np
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import permutation_test_score


# ===== 配置 =====
CSV_PATH = "machine_learning.csv"
TARGET = "cb_factor"
FEATURES = [
    'Hariri_Tian_L', 'Hariri_Tian_R', 'Hariri_Tian_L_Medial_Emo_Sha',
    'Hariri_Tian_R_Medial_Emo_Sha', 'Hariri_Tian_L_Lateral_Emo_Sha',
    'Hariri_Tian_R_Lateral_Emo_Sha', 'Hariri_Tian_L_Ce_Emo_Sha',
    'Hariri_Tian_R_Ce_Emo_Sha', 'Hariri_Tian_LI', 'Hariri_Tian_L_Medial_LI',
    'Hariri_Tian_Lateral_LI', 'Hariri_Tian_Ce_LI', 'CESD_Total', 'SAI_Total',
    'CERQ_M', 'BSL_Total'
]
SEED = 42
OUTPUT_DIR = Path.cwd()

# ===== data loading =====
def load_and_preprocess():
    df = pd.read_csv(CSV_PATH).replace('', np.nan)
    df = df.drop(columns=['ID'], errors='ignore')
    X, y = df[FEATURES], pd.to_numeric(df[TARGET], errors='coerce')

    mask = y.notna()
    X, y = X[mask], y[mask]

    # 转换为数值
    X = X.apply(pd.to_numeric, errors='coerce')

    # 缺失值填充
    X = SimpleImputer(strategy='median').fit_transform(X)

    # 标准化
    X = StandardScaler().fit_transform(X)

    return X, y

# ===== LASSO  =====
def lasso_feature_selection(X, y, feature_names):
    lasso = LassoCV(cv=5, random_state=SEED).fit(X, y)
    coef = pd.Series(lasso.coef_, index=feature_names)

    selected_features = coef[coef != 0].index.tolist()
    print("\n===== LASSO 选择的特征 =====")
    print(selected_features)

    return selected_features

# ===== RF + GridSearchCV =====
def train_with_gridsearch(X, y, feature_names):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    rf = RandomForestRegressor(random_state=SEED)

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 20],
        "max_features": ["auto", "sqrt", "log2"],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2]
    }

    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Prediction
    y_pred = best_model.predict(X_test)

    # ===== 打印最终结果 =====
    print("\n===== 最终结果汇报 =====")
    print("最佳参数:", grid_search.best_params_)
    print("最佳CV R²:", grid_search.best_score_)
    print(f"测试集 R²: {r2_score(y_test, y_pred):.4f}")
    print(f"测试集 MSE: {mean_squared_error(y_test, y_pred):.4f}")
    corr = np.corrcoef(y_test, y_pred)[0, 1]
    print(f"测试集 Pearson correlation: {corr:.4f}")

    # 特征重要性
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": best_model.feature_importances_
    }).sort_values("Importance", ascending=False)

    return importance_df, best_model, X_test, y_test

# ===== 绘图 =====
def plot_importance(df):
    plt.figure(figsize=(8, 6))
    plt.barh(df["Feature"], df["Importance"], color="skyblue")
    plt.title("RandomForest Feature Importance (after LASSO)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()

# ===== 主程序 =====
if __name__ == "__main__":
    warnings.filterwarnings("ignore")

    X, y = load_and_preprocess()

    # LASSO 特征选择
    selected_features = lasso_feature_selection(X, y, FEATURES)

    # 筛选后的 X
    X_selected = pd.DataFrame(X, columns=FEATURES)[selected_features].values

    # RF + GridSearch
    fi_rf, best_model, X_test, y_test = train_with_gridsearch(X_selected, y, selected_features)

    # 绘图
    plot_importance(fi_rf)
    
    # permutation test
    print("\n===== permutation test (置换检验) =====")
    score, perm_scores, p_value = permutation_test_score(
        best_model, X_test, y_test,
        scoring="r2", cv=5, n_permutations=1000, random_state=SEED, n_jobs=-1
    )
    print(f"真实 R² = {score:.4f}, p-value = {p_value:.4f}")


    # 保存结果
    fi_rf.to_csv(OUTPUT_DIR / "feature_importance_rf_lasso.csv", index=False)
    
