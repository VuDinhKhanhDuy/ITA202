from sklearn.datasets import load_breast_cancer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV

# 1. Tải tập dữ liệu 'breast_cancer'
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Khởi tạo mô hình K-Nearest Neighbors
knn = KNeighborsClassifier()

# 3. Cấu hình dictionary chứa các siêu tham số cần tinh chỉnh
param_grid = {
    "n_neighbors": list(range(1, 21)),
    "weights": ["uniform", "distance"],
}

# 4. Sử dụng GridSearchCV với k=5
grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X, y)

# 5. In ra bộ tham số tốt nhất và độ chính xác cao nhất
print("Bộ tham số tốt nhất (best_params_):", grid_search.best_params_)
print(f"Độ chính xác cao nhất (best_score_): {grid_search.best_score_:.4f}")
