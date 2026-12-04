import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

# 1. Tạo tập dữ liệu giả theo hàm sin có nhiễu
np.random.seed(42)
n_samples = 30
X = np.sort(np.random.rand(n_samples))
y_true_func = lambda x: np.sin(2 * np.pi * x)
y = y_true_func(X) + np.random.randn(n_samples) * 0.25

X_train = X[:, np.newaxis]
X_plot = np.linspace(0, 1, 200)[:, np.newaxis]

# 2. Huấn luyện 3 mô hình Linear Regression + Polynomial Features với bậc 1, 4, 15
degrees = [1, 4, 15]
labels = [
    "Bậc 1 (Underfitting - Bias cao)",
    "Bậc 4 (Good fit - Cân bằng)",
    "Bậc 15 (Overfitting - Variance cao)",
]
colors = ["orange", "green", "red"]

plt.figure(figsize=(15, 4.5))

for i, (deg, label, color) in enumerate(zip(degrees, labels, colors), start=1):
    model = make_pipeline(PolynomialFeatures(degree=deg), LinearRegression())
    model.fit(X_train, y)
    y_pred = model.predict(X_plot)

    plt.subplot(1, 3, i)
    plt.scatter(X, y, color="steelblue", edgecolor="k", s=35, label="Dữ liệu thực tế")
    plt.plot(X_plot, y_true_func(X_plot), color="gray", linestyle="--", label="Hàm sin gốc")
    plt.plot(X_plot, y_pred, color=color, linewidth=2, label=f"Dự đoán (bậc {deg})")
    plt.title(label)
    plt.xlabel("X")
    plt.ylabel("y")
    plt.ylim(-2, 2)
    plt.legend(loc="best", fontsize=8)
    plt.grid(alpha=0.3)

plt.tight_layout()
output_img = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bai1_bieu_do.png")
plt.savefig(output_img, dpi=150)
print(f"Đã lưu biểu đồ tại: {output_img}")
plt.show()
