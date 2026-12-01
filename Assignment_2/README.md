# Assignment Giai đoạn 2: Tối ưu hóa và Hoàn thiện dự án Machine Learning
**Môn học: Học máy cơ bản (ITA202) - FPT Polytechnic**

Thư mục này chứa toàn bộ sản phẩm bàn giao cho **Giai đoạn 2** của bài Assignment, tiếp nối kết quả tiền xử lý và mô hình cơ sở (Linear Regression) ở Giai đoạn 1.

---

## 📁 Cấu trúc thư mục Assignment 2

```text
Assignment_2/
├── data/
│   └── housing.csv                                    # Dữ liệu gốc California Housing
├── images/                                            # Biểu đồ đánh giá & so sánh Giai đoạn 2
│   ├── models_comparison.png
│   ├── overfitting_underfitting_comparison.png
│   ├── best_model_actual_vs_predicted.png
│   └── feature_importances.png
├── models/
│   └── california_housing_best_model.pkl              # Pipeline tối ưu đã đóng gói bằng joblib
├── assignment_2_machine_learning.ipynb                # Jupyter Notebook Giai đoạn 2 (Nhiệm vụ 6 -> 10)
├── main_giai_doan_2.py                                # Script huấn luyện, GridSearchCV & xuất .pkl
├── predict_sample.py                                  # Script kiểm thử nạp .pkl & dự đoán mẫu mới
├── model_comparison_summary.csv                       # Bảng tổng hợp kết quả 5 mô hình
├── Bao_Cao_Assignment_Giai_Doan_2_VuDinhKhanhDuy_ITA202.docx  # Báo cáo Word nộp bài
└── README.md                                          # Tài liệu hướng dẫn
```

---

## 🚀 Hướng dẫn chạy

1. **Chạy toàn bộ quy trình tối ưu hóa và đóng gói `.pkl`:**
   ```bash
   python main_giai_doan_2.py
   ```
2. **Kiểm thử nạp mô hình `.pkl` và dự đoán dữ liệu mới:**
   ```bash
   python predict_sample.py
   ```
3. **Mở Jupyter Notebook:**
   Mở `assignment_2_machine_learning.ipynb` trong VS Code hoặc Jupyter và chọn **Run All**.
