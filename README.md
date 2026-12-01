# ITA202 - Học máy cơ bản (Machine Learning Fundamentals)
**FPT Polytechnic**

Repository lưu trữ các bài thực hành Lab và Assignment môn **Học máy cơ bản (ITA202)**.

---

## 📂 Danh mục nội dung

### 1. Bài tập thực hành (Labs)
* `lab1.rar`: Bài thực hành Lab 1
* `lab2.rar`: Bài thực hành Lab 2
* `lab3.py`: Bài thực hành Lab 3

### 2. Assignment môn học (Dự án Machine Learning Hoàn chỉnh)
* [Assignment_1/](Assignment_1/): **Giai đoạn 1 - Chuẩn bị dữ liệu và Xây dựng mô hình Cơ sở**
  * Đề tài: Dự đoán giá nhà California (California Housing Price Prediction)
  * Bao gồm: Dữ liệu gốc & dữ liệu đã tiền xử lý (`housing_preprocessed.csv`), làm sạch missing values, chuẩn hóa `StandardScaler` & `OneHotEncoder`, mô hình cơ sở `Linear Regression`, trực quan hóa và báo cáo Giai đoạn 1.
* [Assignment_2/](Assignment_2/): **Giai đoạn 2 - Tối ưu hóa và Hoàn thiện dự án**
  * Thử nghiệm các mô hình nâng cao (`KNN`, `Decision Tree`, `Random Forest`) và phân tích `Underfitting` / `Overfitting`.
  * Đóng gói `Pipeline` (`ColumnTransformer` + `RandomForestRegressor`) và tối ưu siêu tham số bằng `GridSearchCV` + Cross-Validation ($R^2 = 0.8189$, $RMSE = \$48,711.32$).
  * Đóng gói mô hình cuối cùng ra file `.pkl` (`models/california_housing_best_model.pkl`) bằng `joblib`, kèm script kiểm thử `predict_sample.py` và báo cáo Word hoàn chỉnh.
