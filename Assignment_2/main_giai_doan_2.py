"""
=============================================================================
ASSIGNMENT GIAI ĐOẠN 2: TỐI ƯU HÓA VÀ HOÀN THIỆN DỰ ÁN MACHINE LEARNING
Môn học: Học máy cơ bản (ITA202) - FPT Polytechnic
Đề tài: Dự đoán giá nhà California (California Housing Price Prediction)
=============================================================================
Nhiệm vụ Giai đoạn 2 (tiếp nối Giai đoạn 1):
6. Thử nghiệm mô hình nâng cao: KNN, Decision Tree, Random Forest.
7. Xây dựng Pipeline: Đóng gói toàn bộ quy trình tiền xử lý và mô hình.
8. Tối ưu hóa siêu tham số: Sử dụng GridSearchCV và Cross-Validation.
9. Đánh giá và So sánh: So sánh mô hình nâng cao với mô hình cơ sở Giai đoạn 1.
10. Đóng gói: Lưu mô hình cuối cùng ra file '.pkl' bằng thư viện 'joblib'.
=============================================================================
"""

import os
import time
import matplotlib
matplotlib.use('Agg')  # Backend không cần GUI khi xuất ảnh
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Thiết lập phong cách biểu đồ
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def evaluate_metrics(y_true, y_pred):
    """Tính toán các chỉ số đánh giá hồi quy: MAE, MSE, RMSE, R2."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, r2


def run_giai_doan_2():
    start_time = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, 'data', 'housing.csv')
    img_dir = os.path.join(base_dir, 'images')
    model_dir = os.path.join(base_dir, 'models')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    print("=" * 80)
    print("ASSIGNMENT GIAI ĐOẠN 2: TỐI ƯU HÓA VÀ HOÀN THIỆN DỰ ÁN MACHINE LEARNING")
    print("MÔN: HỌC MÁY CƠ BẢN (ITA202) - FPT POLYTECHNIC")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # NẠP DỮ LIỆU & TÁI LẬP QUY TRÌNH CHIA TẬP TRAIN/TEST NHƯ GIAI ĐOẠN 1
    # -------------------------------------------------------------------------
    df = pd.read_csv(data_path)

    # Kỹ nghệ đặc trưng (Feature Engineering) nhất quán với Giai đoạn 1
    df['rooms_per_household'] = df['total_rooms'] / df['households']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']

    X = df.drop(columns=['median_house_value'])
    y = df['median_house_value']

    # Chia tập Train (80%) và Test (20%) cùng random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n- Dữ liệu Train (80%): {X_train.shape[0]} mẫu | Test (20%): {X_test.shape[0]} mẫu")

    num_cols = [c for c in X.columns if c != 'ocean_proximity']
    cat_cols = ['ocean_proximity']

    # Bộ tiền xử lý ColumnTransformer (dùng chung cho mọi mô hình để so sánh công bằng)
    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols),
        ('cat', Pipeline([
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), cat_cols)
    ])

    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    results = []

    def record_model(name, model, X_tr, X_te):
        """Huấn luyện, đánh giá trên Train & Test và lưu kết quả."""
        model.fit(X_tr, y_train)
        tr_mae, tr_mse, tr_rmse, tr_r2 = evaluate_metrics(y_train, model.predict(X_tr))
        te_mae, te_mse, te_rmse, te_r2 = evaluate_metrics(y_test, model.predict(X_te))
        print(f"\n[{name}]")
        print(f"  Train -> RMSE: ${tr_rmse:,.2f} | R²: {tr_r2:.4f}")
        print(f"  Test  -> RMSE: ${te_rmse:,.2f} | R²: {te_r2:.4f} | MAE: ${te_mae:,.2f}")
        results.append({
            'Model': name,
            'Train RMSE': tr_rmse,
            'Train R2': tr_r2,
            'Test MAE': te_mae,
            'Test MSE': te_mse,
            'Test RMSE': te_rmse,
            'Test R2': te_r2
        })
        return model

    # -------------------------------------------------------------------------
    # ĐỐI CHIẾU MÔ HÌNH CƠ SỞ GIAI ĐOẠN 1 (LINEAR REGRESSION)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("ĐỐI CHIẾU MÔ HÌNH CƠ SỞ GIAI ĐOẠN 1 & THỬ NGHIỆM MÔ HÌNH NÂNG CAO (NHIỆM VỤ 6)")
    print("-" * 80)

    record_model('1. Linear Regression (Baseline GĐ1)', LinearRegression(), X_train_prep, X_test_prep)

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 6: THỬ NGHIỆM MÔ HÌNH NÂNG CAO (KNN, DECISION TREE, RANDOM FOREST)
    # -------------------------------------------------------------------------
    record_model('2. KNN Regressor (k=9)', KNeighborsRegressor(n_neighbors=9), X_train_prep, X_test_prep)
    record_model('3. Decision Tree Regressor', DecisionTreeRegressor(random_state=42), X_train_prep, X_test_prep)
    record_model(
        '4. Random Forest (Mặc định)',
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        X_train_prep,
        X_test_prep
    )

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 7 & 8: XÂY DỰNG PIPELINE VÀ TỐI ƯU HÓA SIÊU THAM SỐ (GRIDSEARCHCV)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("XÂY DỰNG PIPELINE & TỐI ƯU HÓA SIÊU THAM SỐ BẰNG GRIDSEARCHCV (NHIỆM VỤ 7 & 8)")
    print("-" * 80)

    # Đóng gói toàn bộ quy trình tiền xử lý + mô hình vào một Pipeline duy nhất
    full_pipeline = Pipeline(steps=[
        ('preprocessor', ColumnTransformer(transformers=[
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), num_cols),
            ('cat', Pipeline([
                ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), cat_cols)
        ])),
        ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
    ])

    # Lưới siêu tham số (Hyperparameter Grid) để tìm cấu hình tốt nhất
    param_grid = {
        'regressor__n_estimators': [50, 100],
        'regressor__max_depth': [20, None],
        'regressor__min_samples_split': [2, 5],
        'regressor__max_features': [0.5, 0.8]
    }

    print("Đang chạy GridSearchCV (3-Fold Cross-Validation trên 16 tổ hợp = 48 lượt fit)...")
    grid_search = GridSearchCV(
        estimator=full_pipeline,
        param_grid=param_grid,
        cv=3,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)

    best_pipeline = grid_search.best_estimator_
    print("\n-> Bộ siêu tham số tối ưu nhất (Best Params):")
    for k, v in grid_search.best_params_.items():
        print(f"   - {k}: {v}")

    # Kiểm tra Cross-Validation RMSE trên tập Train cho Best Pipeline
    cv_scores = cross_val_score(
        best_pipeline, X_train, y_train, cv=3,
        scoring='neg_mean_squared_error', n_jobs=-1
    )
    cv_rmse = np.sqrt(-cv_scores)
    print(f"-> Cross-Validation RMSE (3-Fold): ${cv_rmse.mean():,.2f} (+/- ${cv_rmse.std():,.2f})")

    # Đánh giá Best Pipeline trên Train và Test
    y_train_best = best_pipeline.predict(X_train)
    y_test_best = best_pipeline.predict(X_test)
    tr_mae, tr_mse, tr_rmse, tr_r2 = evaluate_metrics(y_train, y_train_best)
    te_mae, te_mse, te_rmse, te_r2 = evaluate_metrics(y_test, y_test_best)

    print(f"\n[5. Random Forest (Pipeline + GridSearchCV)]")
    print(f"  Train -> RMSE: ${tr_rmse:,.2f} | R²: {tr_r2:.4f}")
    print(f"  Test  -> RMSE: ${te_rmse:,.2f} | R²: {te_r2:.4f} | MAE: ${te_mae:,.2f}")

    results.append({
        'Model': '5. Random Forest (Pipeline + GridSearchCV)',
        'Train RMSE': tr_rmse,
        'Train R2': tr_r2,
        'Test MAE': te_mae,
        'Test MSE': te_mse,
        'Test RMSE': te_rmse,
        'Test R2': te_r2
    })

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 9: ĐÁNH GIÁ, SO SÁNH & TRỰC QUAN HÓA KẾT QUẢ
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("BẢNG TỔNG HỢP SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH (GIAI ĐOẠN 1 VS GIAI ĐOẠN 2)")
    print("=" * 80)
    df_summary = pd.DataFrame(results)
    print(df_summary[['Model', 'Train RMSE', 'Train R2', 'Test MAE', 'Test RMSE', 'Test R2']].to_string(index=False))

    # Lưu bảng so sánh ra CSV để dễ đưa vào báo cáo
    df_summary.to_csv(os.path.join(base_dir, 'model_comparison_summary.csv'), index=False)

    # Biểu đồ 1: So sánh Test RMSE và Test R² giữa các mô hình
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(data=df_summary, x='Test RMSE', y='Model', ax=axes[0], hue='Model', palette='Blues_r', legend=False)
    axes[0].set_title("So sánh Sai số Test RMSE (Càng thấp càng tốt)", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Test RMSE ($ USD)", fontsize=11)
    axes[0].set_ylabel("")
    axes[0].set_xlim(0, df_summary['Test RMSE'].max() * 1.18)
    for i, v in enumerate(df_summary['Test RMSE']):
        axes[0].text(v + 800, i, f"${v:,.0f}", va='center', fontweight='bold', fontsize=9.5)

    sns.barplot(data=df_summary, x='Test R2', y='Model', ax=axes[1], hue='Model', palette='Greens_d', legend=False)
    axes[1].set_title("So sánh Hệ số Xác định Test R² (Càng cao càng tốt)", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Test R²", fontsize=11)
    axes[1].set_ylabel("")
    axes[1].set_xlim(0, 1.05)
    for i, v in enumerate(df_summary['Test R2']):
        axes[1].text(v + 0.012, i, f"{v:.4f}", va='center', fontweight='bold', fontsize=9.5)

    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, 'models_comparison.png'), dpi=300)
    plt.close()

    # Biểu đồ 2: Phân tích Overfitting / Underfitting (Train R² vs Test R²)
    df_melt = df_summary.melt(
        id_vars='Model', value_vars=['Train R2', 'Test R2'],
        var_name='Tập dữ liệu', value_name='R2 Score'
    )
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_melt, x='Model', y='R2 Score', hue='Tập dữ liệu', palette=['#4c72b0', '#dd8452'])
    plt.title("So sánh Train R² vs Test R² (Nhận diện Underfitting & Overfitting)", fontsize=13, fontweight='bold')
    plt.ylabel("Hệ số xác định R²", fontsize=11)
    plt.xlabel("")
    plt.xticks(rotation=15, ha='right')
    plt.ylim(0, 1.1)
    plt.legend(title='')
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, 'overfitting_underfitting_comparison.png'), dpi=300)
    plt.close()

    # Biểu đồ 3: Thực tế vs Dự đoán của Best Model (Pipeline + GridSearchCV)
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_test_best, alpha=0.35, color='seagreen', s=20)
    min_v = min(y_test.min(), y_test_best.min())
    max_v = max(y_test.max(), y_test_best.max())
    plt.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Đường chuẩn lý tưởng (y = x)')
    plt.title(f"Best Model: Thực tế vs Dự đoán (Test R² = {te_r2:.4f})", fontsize=13, fontweight='bold')
    plt.xlabel("Giá thực tế ($ USD)", fontsize=11)
    plt.ylabel("Giá dự đoán ($ USD)", fontsize=11)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, 'best_model_actual_vs_predicted.png'), dpi=300)
    plt.close()

    # Biểu đồ 4: Top 10 Đặc trưng quan trọng nhất (Feature Importances)
    fitted_prep = best_pipeline.named_steps['preprocessor']
    cat_names = fitted_prep.named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(cat_cols)
    all_features = list(num_cols) + list(cat_names)
    importances = best_pipeline.named_steps['regressor'].feature_importances_
    df_imp = pd.DataFrame({'Feature': all_features, 'Importance': importances}).sort_values(
        by='Importance', ascending=False
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_imp.head(10), x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
    plt.title("Top 10 Đặc trưng quan trọng nhất (Random Forest Tối ưu)", fontsize=13, fontweight='bold')
    plt.xlabel("Mức độ quan trọng (Feature Importance)", fontsize=11)
    plt.ylabel("Đặc trưng", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(img_dir, 'feature_importances.png'), dpi=300)
    plt.close()
    print("\n-> Đã lưu toàn bộ 4 biểu đồ đánh giá vào thư mục images/.")

    # -------------------------------------------------------------------------
    # NHIỆM VỤ 10: ĐÓNG GÓI MÔ HÌNH RA FILE .PKL BẰNG JOBLIB
    # -------------------------------------------------------------------------
    model_path = os.path.join(model_dir, 'california_housing_best_model.pkl')
    joblib.dump(best_pipeline, model_path, compress=3)
    size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"\n[NHIỆM VỤ 10] Đã đóng gói Pipeline tối ưu tại: {model_path} ({size_mb:.2f} MB)")

    elapsed = time.time() - start_time
    print(f"\nHOÀN THÀNH GIAI ĐOẠN 2 TRONG {elapsed:.2f} GIÂY!")
    print("=" * 80)


if __name__ == '__main__':
    run_giai_doan_2()
