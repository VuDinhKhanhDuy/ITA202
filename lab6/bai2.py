import numpy as np
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score

# 1. Tải tập dữ liệu 'digits'
digits = load_digits()
X, y = digits.data, digits.target

# 2. Khởi tạo mô hình Decision Tree
model = DecisionTreeClassifier(random_state=42)

# 3. Đánh giá bằng 5-fold cross-validation
scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

# 4. In mảng kết quả và giá trị trung bình
print("Độ chính xác (accuracy) của 5 lần chạy:", np.round(scores, 4))
print(f"Accuracy trung bình: {scores.mean():.4f} (+/- {scores.std():.4f})")
