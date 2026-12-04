from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# 1. Tải dữ liệu 'wine'
wine = load_wine()
X, y = wine.data, wine.target

# 2. Chia dữ liệu thành tập Train và Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Chuẩn hóa dữ liệu với StandardScaler (chỉ fit trên tập Train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Khởi tạo mô hình SVC
svc = SVC(random_state=42)

# 5. Dùng GridSearchCV trên tập Train để tìm tham số tốt nhất
param_grid = {
    "C": [0.1, 1, 10, 100],
    "kernel": ["linear", "rbf", "poly"],
    "gamma": ["scale", "auto"],
}

grid_search = GridSearchCV(
    estimator=svc,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)

# 6. Huấn luyện mô hình tốt nhất bằng toàn bộ tập Train (GridSearchCV tự động refit=True)
grid_search.fit(X_train_scaled, y_train)

print("Tham số tốt nhất:", grid_search.best_params_)
print(f"Cross-validation accuracy tốt nhất trên tập Train: {grid_search.best_score_:.4f}")

# 7. Dự đoán trên tập Test và in ra classification_report
y_pred = grid_search.predict(X_test_scaled)
print("\nClassification Report trên tập Test:")
print(classification_report(y_test, y_pred, target_names=wine.target_names))
