"""
Lab 7: Học kết hợp (Ensemble Learning) và Chuẩn bị Mini Project
Môn: Học máy cơ bản - FPT Polytechnic
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine, load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.metrics import accuracy_score


def bai_1():
    print("=" * 60)
    print("BÀI 1: Sử dụng Random Forest Classifier (Tập dữ liệu Wine)")
    print("=" * 60)

    # 1. Tải tập dữ liệu 'wine' từ sklearn.datasets
    wine = load_wine()
    X, y = wine.data, wine.target

    # 2. Chia dữ liệu thành tập Train và Test (tỷ lệ 80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Khởi tạo và huấn luyện hai mô hình
    dt_model = DecisionTreeClassifier(random_state=42)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

    dt_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    # 4. Dự đoán và tính toán độ chính xác (accuracy) trên tập Test
    dt_pred = dt_model.predict(X_test)
    rf_pred = rf_model.predict(X_test)

    dt_acc = accuracy_score(y_test, dt_pred)
    rf_acc = accuracy_score(y_test, rf_pred)

    print(f"Độ chính xác Decision Tree: {dt_acc:.4f} ({dt_acc * 100:.2f}%)")
    print(f"Độ chính xác Random Forest: {rf_acc:.4f} ({rf_acc * 100:.2f}%)")

    # 5. So sánh kết quả
    if rf_acc > dt_acc:
        print("-> Nhận xét: Random Forest đạt độ chính xác cao hơn Decision Tree đơn lẻ "
              "nhờ kết hợp nhiều cây quyết định, giúp giảm phương sai và hạn chế overfitting.")
    elif rf_acc == dt_acc:
        print("-> Nhận xét: Hai mô hình đạt độ chính xác bằng nhau trên tập Test này, "
              "tuy nhiên Random Forest thường ổn định hơn trên dữ liệu mới.")
    else:
        print("-> Nhận xét: Decision Tree đạt độ chính xác cao hơn trên lần chia này, "
              "nhưng Random Forest thường tổng quát hóa tốt hơn.")


def bai_2():
    print("\n" + "=" * 60)
    print("BÀI 2: Xây dựng Pipeline hoàn chỉnh")
    print("=" * 60)

    # 1. Tạo một tập dữ liệu giả với một vài giá trị NaN
    X, y = make_classification(
        n_samples=200, n_features=5, n_informative=3, n_redundant=1, random_state=42
    )
    rng = np.random.default_rng(42)
    # Chèn ngẫu nhiên khoảng 10% giá trị NaN vào X
    nan_mask = rng.random(X.shape) < 0.1
    X_missing = X.copy()
    X_missing[nan_mask] = np.nan

    print(f"Số lượng giá trị NaN đã tạo trong dữ liệu: {np.isnan(X_missing).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_missing, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Sử dụng Pipeline để nối: SimpleImputer -> StandardScaler -> RandomForestClassifier
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    # 3. Huấn luyện Pipeline trên dữ liệu
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("Pipeline đã được huấn luyện thành công!")
    print(f"Độ chính xác của Pipeline trên tập Test: {acc:.4f} ({acc * 100:.2f}%)")


def bai_3():
    print("\n" + "=" * 60)
    print("BÀI 3: Chuẩn bị dữ liệu cho Mini Project (Titanic)")
    print("=" * 60)

    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

    # 1. Tải tập dữ liệu từ URL công khai
    df = pd.read_csv(url)

    # 2. Hiển thị 5 dòng đầu tiên
    print("\n--- 5 dòng đầu tiên (head) ---")
    print(df.head())

    # 3. Kiểm tra thông tin dữ liệu (.info()) và tóm tắt thống kê (.describe())
    print("\n--- Thông tin dữ liệu (info) ---")
    df.info()

    print("\n--- Tóm tắt thống kê (describe) ---")
    print(df.describe())

    # 4. Nhận diện các cột có giá trị khuyết thiếu
    missing_counts = df.isnull().sum()
    missing_cols = missing_counts[missing_counts > 0]
    print("\n--- Các cột có giá trị khuyết thiếu ---")
    if missing_cols.empty:
        print("Không có giá trị khuyết thiếu.")
    else:
        for col, count in missing_cols.items():
            pct = (count / len(df)) * 100
            print(f"- {col}: {count} giá trị thiếu ({pct:.2f}%)")


def bai_4():
    print("\n" + "=" * 60)
    print("BÀI 4: Chương trình Demo Pipeline kết hợp GridSearchCV")
    print("=" * 60)

    # 1. Tải tập dữ liệu 'breast_cancer'
    cancer = load_breast_cancer()
    X, y = cancer.data, cancer.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Xây dựng Pipeline gồm StandardScaler và RandomForestClassifier
    # Dùng make_pipeline để tên bước tự động là 'standardscaler' và 'randomforestclassifier'
    pipe = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(random_state=42),
    )

    # 3. Cấu hình GridSearchCV để tinh chỉnh siêu tham số
    param_grid = {
        "randomforestclassifier__n_estimators": [50, 100, 200],
        "randomforestclassifier__max_depth": [None, 10, 20],
    }

    grid_search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )

    grid_search.fit(X_train, y_train)

    # 4. In ra tham số tốt nhất và độ chính xác tương ứng
    test_pred = grid_search.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)

    print(f"Tham số tốt nhất (best_params_): {grid_search.best_params_}")
    print(f"Độ chính xác Cross-Validation tốt nhất (best_score_): {grid_search.best_score_:.4f}")
    print(f"Độ chính xác trên tập Test: {test_acc:.4f} ({test_acc * 100:.2f}%)")


if __name__ == "__main__":
    bai_1()
    bai_2()
    bai_3()
    bai_4()
