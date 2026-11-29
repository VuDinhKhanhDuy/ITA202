"""
Lab 5: Thuật toán dựa trên khoảng cách và Cây quyết định
Môn: Học máy cơ bản - FPT Polytechnic
"""

# ==========================================
# BÀI 1: Phân loại với K-Nearest Neighbors (KNN)
# ==========================================
print("=" * 50)
print("BÀI 1: Phân loại với KNN")
print("=" * 50)

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Tải tập dữ liệu Iris
iris = load_iris()
X = iris.data
y = iris.target

# 2. Chia dữ liệu thành tập huấn luyện và kiểm tra (tỉ lệ 7:3)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Huấn luyện mô hình KNN với n_neighbors = 5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# 4. Dự đoán và in ra độ chính xác
y_pred_knn = knn.predict(X_test)
acc_knn = accuracy_score(y_test, y_pred_knn)
print(f"Độ chính xác (Accuracy) của KNN (k=5): {acc_knn:.4f}\n")


# ==========================================
# BÀI 2: Gom cụm với K-Means (Bài 5.1)
# ==========================================
print("=" * 50)
print("BÀI 2: Gom cụm với K-Means")
print("=" * 50)

from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 1. Tạo 3 cụm dữ liệu giả lập bằng make_blobs
X_blob, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)

# 2. Áp dụng thuật toán K-Means gom thành 3 cụm
kmeans = KMeans(n_clusters=3, random_state=42)
y_kmeans = kmeans.fit_predict(X_blob)
centroids = kmeans.cluster_centers_

# 3. Trực quan hóa kết quả gom cụm bằng Scatter Plot
plt.figure(figsize=(8, 6))
plt.scatter(X_blob[:, 0], X_blob[:, 1], c=y_kmeans, s=50, cmap='viridis', alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, marker='X', label='Tâm cụm (Centroids)')
plt.title("Gom cụm K-Means (3 Cụm)")
plt.xlabel("Tọa độ đặc trưng 1")
plt.ylabel("Tọa độ đặc trưng 2")
plt.legend()
plt.grid(True)
print("Đang hiển thị biểu đồ K-Means... (Đóng cửa sổ biểu đồ để tiếp tục chạy bài tiếp theo)")
plt.show()


# ==========================================
# BÀI 3: Phân loại với Cây quyết định (Decision Tree)
# ==========================================
print("=" * 50)
print("BÀI 3: Phân loại với Cây quyết định")
print("=" * 50)

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report

# 1. Huấn luyện mô hình Cây quyết định trên dữ liệu Iris (từ Bài 1)
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# 2. Dự đoán và tính độ chính xác
y_pred_dt = dt_model.predict(X_test)
acc_dt = accuracy_score(y_test, y_pred_dt)

print(f"Độ chính xác Decision Tree: {acc_dt:.4f}")
print(f"Độ chính xác KNN (Bài 1):   {acc_knn:.4f}")

if acc_dt > acc_knn:
    print("=> Kết luận: Cây quyết định đạt độ chính xác cao hơn KNN.")
elif acc_dt < acc_knn:
    print("=> Kết luận: KNN đạt độ chính xác cao hơn Cây quyết định.")
else:
    print("=> Kết luận: Cả hai mô hình đạt độ chính xác tương đương nhau.")

# 3. In báo cáo phân loại (Classification Report)
print("\nBáo cáo phân loại của Decision Tree:")
print(classification_report(y_test, y_pred_dt, target_names=iris.target_names))

print("""
Nhận xét so sánh KNN và Decision Tree:
- Decision Tree: Dễ hiểu, trực quan, giải thích được logic phân loại dưới dạng cây quyết định (if-else). Tốc độ dự đoán rất nhanh. Dễ bị quá khớp (overfitting) nếu cây quá sâu.
- KNN: Đơn giản, không mất thời gian huấn luyện (lazy learning). Tốc độ dự đoán chậm với tập dữ liệu lớn do phải tính toán khoảng cách đến toàn bộ các mẫu dữ liệu, nhạy cảm với thang đo đặc trưng.
""")


# ==========================================
# BÀI 4: Quy trình hoàn chỉnh - Lựa chọn mô hình
# ==========================================
print("=" * 50)
print("BÀI 4: Quy trình hoàn chỉnh - Lựa chọn mô hình")
print("=" * 50)

from sklearn.linear_model import LogisticRegression

def evaluate_models(X_train, X_test, y_train, y_test):
    """
    Hàm huấn luyện và đánh giá đồng thời Logistic Regression, KNN và Decision Tree.
    Trả về dictionary chứa độ chính xác của từng mô hình.
    """
    models = {
        'Logistic Regression': LogisticRegression(max_iter=200, random_state=42),
        'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }
    
    results = {}
    print("Kết quả đánh giá các mô hình:")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        print(f"- {name}: Accuracy = {acc:.4f}")
        
    best_model = max(results, key=results.get)
    print(f"\n=> Mô hình tốt nhất: '{best_model}' với Accuracy = {results[best_model]:.4f}")
    return results

# Gọi hàm đánh giá với dữ liệu Iris đã chia ở Bài 1
model_results = evaluate_models(X_train, X_test, y_train, y_test)
