"""
Lab 8: Mini Project - Quy trình Machine Learning End-to-End
Môn: Học máy cơ bản - FPT Polytechnic

Kịch bản hoàn chỉnh kết hợp Bài 1, 2, 3 và 4:
- Bài 1: Tạo dữ liệu giả lập bài toán Phân loại (Churn Prediction), tách X/y, chia Train/Test (75% - 25%).
- Bài 2: Xây dựng Baseline Model với Pipeline (StandardScaler + LogisticRegression).
- Bài 3: Tối ưu mô hình với RandomForestClassifier + GridSearchCV, in classification_report và vẽ Confusion Matrix.
- Bài 4: Lưu mô hình tốt nhất ra file .pkl bằng joblib, nạp lại và dự đoán trên mẫu dữ liệu mới.
"""

from pathlib import Path
import joblib
import matplotlib

# Sử dụng backend 'Agg' để lưu ảnh biểu đồ không cần mở cửa sổ GUI
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main():
    output_dir = Path(__file__).resolve().parent

    # =========================================================================
    # BÀI 1: Nắm bắt dữ liệu và Tiền xử lý
    # =========================================================================
    print("=" * 65)
    print("BÀI 1: Nắm bắt dữ liệu và Tiền xử lý")
    print("=" * 65)

    # Tạo tập dữ liệu giả lập cho bài toán phân loại nhị phân (ví dụ: Churn Prediction)
    X_raw, y_raw = make_classification(
        n_samples=1000,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        n_classes=2,
        weights=[0.7, 0.3],  # 70% không rời bỏ (0), 30% rời bỏ (1)
        random_state=42,
    )

    feature_names = [
        "tenure_months",
        "monthly_charges",
        "total_charges",
        "support_calls",
        "contract_length",
        "usage_score",
    ]

    # Đưa vào DataFrame để dễ quan sát và thực hiện EDA cơ bản
    df = pd.DataFrame(X_raw, columns=feature_names)
    df["churn"] = y_raw

    print("5 dòng đầu của tập dữ liệu giả lập:")
    print(df.head())
    print(f"\nKích thước dữ liệu: {df.shape}")
    print("Phân bố nhãn (0: Ở lại, 1: Rời bỏ):")
    print(df["churn"].value_counts())

    # Tách đặc trưng (Features - X) và nhãn (Labels - y)
    X = df.drop(columns=["churn"])
    y = df["churn"]

    # Chia tập dữ liệu thành Train (75%) và Test (25%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print(f"\nSố mẫu tập Train (75%): {len(X_train)}")
    print(f"Số mẫu tập Test  (25%): {len(X_test)}")

    # =========================================================================
    # BÀI 2: Khởi tạo Baseline Model với Pipeline
    # =========================================================================
    print("\n" + "=" * 65)
    print("BÀI 2: Khởi tạo Baseline Model với Pipeline")
    print("=" * 65)

    # Pipeline cơ bản gồm 2 bước: StandardScaler -> LogisticRegression
    baseline_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )

    # Huấn luyện mô hình Baseline trên tập Train
    baseline_pipeline.fit(X_train, y_train)

    # Dự đoán và đánh giá độ chính xác (Accuracy) trên tập Test
    baseline_pred = baseline_pipeline.predict(X_test)
    baseline_acc = accuracy_score(y_test, baseline_pred)
    print(f"Độ chính xác Baseline (LogisticRegression) trên tập Test: {baseline_acc:.4f} ({baseline_acc * 100:.2f}%)")

    # =========================================================================
    # BÀI 3: Tối ưu và Đánh giá nâng cao
    # =========================================================================
    print("\n" + "=" * 65)
    print("BÀI 3: Tối ưu và Đánh giá nâng cao (RandomForest + GridSearchCV)")
    print("=" * 65)

    # Đổi mô hình trong Pipeline thành RandomForestClassifier
    rf_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("rf", RandomForestClassifier(random_state=42)),
        ]
    )

    # Lưới siêu tham số cần tinh chỉnh cho RandomForestClassifier
    param_grid = {
        "rf__n_estimators": [50, 100, 200],
        "rf__max_depth": [None, 5, 10, 20],
        "rf__min_samples_split": [2, 5],
    }

    # Sử dụng GridSearchCV để tìm bộ siêu tham số tối ưu (5-fold Cross-Validation)
    grid_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    print(f"Tham số tốt nhất (best_params_): {grid_search.best_params_}")
    print(f"Độ chính xác Cross-Validation tốt nhất: {grid_search.best_score_:.4f}")

    # Dự đoán trên tập Test với mô hình tối ưu
    best_pred = best_pipeline.predict(X_test)
    best_acc = accuracy_score(y_test, best_pred)
    print(f"Độ chính xác mô hình tối ưu trên tập Test: {best_acc:.4f} ({best_acc * 100:.2f}%)")

    # In classification_report (Precision, Recall, F1-score)
    print("\n--- Classification Report ---")
    print(classification_report(y_test, best_pred, target_names=["Ở lại (0)", "Rời bỏ (1)"]))

    # Vẽ và lưu Confusion Matrix
    cm = confusion_matrix(y_test, best_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ở lại (0)", "Rời bỏ (1)"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title("Confusion Matrix - Random Forest (Optimized)")
    cm_path = output_dir / "confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"Đã lưu biểu đồ Confusion Matrix tại: {cm_path}")

    # =========================================================================
    # BÀI 4: Chương trình hoàn chỉnh & Xuất mô hình
    # =========================================================================
    print("\n" + "=" * 65)
    print("BÀI 4: Lưu mô hình (.pkl) và Nạp lại để dự đoán mẫu mới")
    print("=" * 65)

    # Lưu Pipeline đã tối ưu ra file .pkl bằng joblib
    model_path = output_dir / "best_churn_pipeline.pkl"
    joblib.dump(best_pipeline, model_path)
    print(f"Đã lưu mô hình thành công tại: {model_path}")

    # Nạp lại (Load) mô hình từ file .pkl
    loaded_pipeline = joblib.load(model_path)
    print("Đã nạp lại mô hình từ file .pkl thành công!")

    # Tạo một mẫu dữ liệu mới để thử dự đoán (dạng DataFrame cùng tên cột như lúc train)
    new_sample = pd.DataFrame(
        [[0.5, 1.2, -0.8, 2.1, -0.3, 0.9]],
        columns=feature_names,
    )
    pred_label = loaded_pipeline.predict(new_sample)[0]
    pred_proba = loaded_pipeline.predict_proba(new_sample)[0]

    label_text = "Rời bỏ (1)" if pred_label == 1 else "Ở lại (0)"
    print("\nMẫu dữ liệu mới:")
    print(new_sample)
    print(f"-> Kết quả dự đoán: {label_text}")
    print(f"-> Xác suất [Ở lại (0), Rời bỏ (1)]: {np.round(pred_proba, 4)}")


if __name__ == "__main__":
    main()
