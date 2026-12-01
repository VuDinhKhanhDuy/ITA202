"""
Script kiểm thử mô hình dự đoán giá nhà California từ file đóng gói .pkl
Assignment Giai đoạn 2 - Môn: Học máy cơ bản (ITA202) - FPT Polytechnic
"""

import os
import joblib
import pandas as pd


def predict_single_house(input_data: dict, model_path: str = None) -> float:
    """
    Nạp Pipeline đã đóng gói (.pkl) và dự đoán giá nhà trung vị (USD).

    input_data: dictionary chứa các thông số đầu vào thô của khu vực nhà ở.
    """
    if model_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'models', 'california_housing_best_model.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Không tìm thấy file mô hình tại: {model_path}. Hãy chạy main_giai_doan_2.py trước!"
        )

    # Nạp toàn bộ Pipeline (bao gồm Imputer, StandardScaler, OneHotEncoder và RandomForest)
    pipeline = joblib.load(model_path)

    df = pd.DataFrame([input_data])
    # Tính toán các đặc trưng kỹ nghệ nhất quán với quá trình huấn luyện
    df['rooms_per_household'] = df['total_rooms'] / df['households']
    df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
    df['population_per_household'] = df['population'] / df['households']

    return float(pipeline.predict(df)[0])


if __name__ == '__main__':
    print("=" * 65)
    print("KIỂM THỬ DỰ ĐOÁN GIÁ NHÀ CALIFORNIA TỪ MÔ HÌNH ĐÓNG GÓI (.PKL)")
    print("=" * 65)

    sample_1 = {
        'longitude': -122.25,
        'latitude': 37.85,
        'housing_median_age': 52.0,
        'total_rooms': 1274.0,
        'total_bedrooms': 235.0,
        'population': 558.0,
        'households': 219.0,
        'median_income': 8.5,
        'ocean_proximity': 'NEAR BAY'
    }

    sample_2 = {
        'longitude': -119.5,
        'latitude': 36.5,
        'housing_median_age': 15.0,
        'total_rooms': 2500.0,
        'total_bedrooms': 500.0,
        'population': 1200.0,
        'households': 450.0,
        'median_income': 2.5,
        'ocean_proximity': 'INLAND'
    }

    pred_1 = predict_single_house(sample_1)
    pred_2 = predict_single_house(sample_2)

    print(f"\n[Mẫu 1] Khu vực vịnh NEAR BAY, thu nhập cao (8.5):")
    print(f"  --> Giá dự đoán: ${pred_1:,.2f} USD")

    print(f"\n[Mẫu 2] Vùng nội địa INLAND, thu nhập thấp (2.5):")
    print(f"  --> Giá dự đoán: ${pred_2:,.2f} USD")
    print("\n" + "=" * 65)
