# Khai phá Đặc trưng và Phân loại Sản phẩm Tự động

Dự án đồ án học phần Khai phá Dữ liệu (Data Mining) của Nhóm 1 - Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp Thực phẩm TP.HCM (HUIT). 

Hệ thống tập trung vào việc tự động phân loại các mặt hàng thương mại điện tử dựa trên dữ liệu phi cấu trúc (Metadata văn bản như tiêu đề, mô tả sản phẩm) và đặc trưng số học (chiều dài vật lý sản phẩm) thành **4 ngành hàng chính**:
1. **Sách & Ấn phẩm (Books)**
2. **Phụ kiện điện thoại (Mobile Accessories)**
3. **Thời trang (Fashion)**
4. **Trang trí nhà cửa (Home Decor)**

---

## 📌 Công nghệ Sử dụng (Tech Stack)
* **Ngôn ngữ lập trình:** Python 3.11+
* **Học máy & Xử lý số liệu:** `scikit-learn`, `pandas`, `numpy`, `joblib`
* **Xử lý ngôn ngữ tự nhiên (NLP):** `nltk` (Tokenization, Lemmatization, Stop-words removal)
* **Cơ sở dữ liệu:** `MongoDB` (Lưu trữ và truy vấn dữ liệu thô dạng bán cấu trúc theo từng chunk)
* **Trực quan hóa dữ liệu:** `matplotlib`, `seaborn`
* **Ứng dụng giao diện trực quan:** `Flask` (Web Application phục vụ Web Demo suy luận thời gian thực)

---

## 📂 Cấu trúc Thư mục Dự án

```text
doan/
├── app/                      # Mã nguồn ứng dụng Web Demo Flask
│   ├── app.py                # File chạy chính của server Flask
│   ├── static/               # Tài nguyên tĩnh (CSS, JS, hình ảnh biểu đồ kết quả)
│   │   └── images/           # Chứa confusion_matrix.png & feature_importance.png
│   └── templates/            # Giao diện HTML (index.html, v.v.)
├── models/                   # Lưu trữ các file nhị phân mô hình sau huấn luyện (joblib)
│   ├── random_forest_model.joblib
│   ├── text_vectorizer.joblib
│   └── num_scaler.joblib
├── src/                      # Các module xử lý logic trong pipeline học máy
│   ├── database.py           # Kết nối, nhập xuất dữ liệu với MongoDB
│   ├── preprocessing.py      # Tiền xử lý văn bản NLP và lọc ngoại lai Z-Score
│   ├── features.py           # Vector hóa TF-IDF kết hợp StandardScaler
│   ├── model.py              # Đóng gói và cấu hình mô hình Random Forest
│   └── evaluate.py           # Đánh giá hiệu năng và vẽ biểu đồ trực quan
├── requirements.txt          # Danh sách các thư viện phụ thuộc cần cài đặt
├── run.py                    # Script chạy toàn bộ pipeline tự động từ A-Z
└── README.md                 # Tài liệu hướng dẫn dự án (này)
```

---

## ⚙️ Quy trình Hoạt động của Hệ thống (Pipeline)

1. **Thu thập & Lưu trữ:** Import tập dữ liệu khổng lồ từ CSV (`train.csv`) chia thành các khối nhỏ (chunking) rồi import vào cơ sở dữ liệu `MongoDB` để xử lý tối ưu bộ nhớ.
2. **Lọc ngoại lai:** Đọc dữ liệu từ MongoDB và áp dụng phương pháp thống kê **Z-Score** trên thuộc tính `PRODUCT_LENGTH` nhằm loại bỏ các bản ghi bị lỗi vật lý (các mẫu có $|Z| > 3$).
3. **Tiền xử lý NLP văn bản:** Làm sạch tiêu đề (`TITLE`) và mô tả (`DESCRIPTION`) bằng cách lọc bỏ thẻ HTML, chỉ giữ lại ký tự chữ cái tiếng Anh, đưa về dạng chữ thường, lọc stop-words và thực hiện chuẩn hóa từ gốc từ (**Lemmatization**).
4. **Trích chọn đặc trưng:** 
   * Áp dụng **TF-IDF** cho phần văn bản để chọn ra 5.000 đặc trưng từ vựng có ý nghĩa nhất.
   * Áp dụng **StandardScaler** chuẩn hóa thuộc tính chiều dài `PRODUCT_LENGTH`.
   * Ghép đặc trưng thành một vector thống nhất **5.001 chiều** đại diện cho mỗi sản phẩm.
5. **Huấn luyện mô hình:** Sử dụng thuật toán **Random Forest Classifier** tối ưu với $150$ cây quyết định (`n_estimators=150`) và khống chế chiều sâu tối đa của cây (`max_depth=30`) để tránh hiện tượng quá khớp (overfitting).
6. **Đánh giá hiệu năng:** Đánh giá chéo trên 20% dữ liệu kiểm thử (Test Set) thu được độ chính xác (Accuracy) vượt trội lên tới **97,13%** và lưu trữ các đồ thị trực quan phục vụ demo.

---

## 🚀 Hướng dẫn Cài đặt và Khởi chạy

### Bước 1: Chuẩn bị Môi trường và MongoDB
1. Hãy đảm bảo bạn đã cài đặt Python 3.11+.
2. Khởi chạy dịch vụ **MongoDB** cục bộ tại máy cá nhân (`localhost:27017`).
3. Chuẩn bị file dữ liệu lớn `train.csv` nằm cùng thư mục gốc của dự án `doan/`.

### Bước 2: Cài đặt Thư viện Phụ thuộc
Mở terminal tại thư mục dự án và chạy lệnh sau để cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

### Bước 3: Huấn luyện Mô hình từ Đầu
Chạy script pipeline để thực hiện import MongoDB, tiền xử lý dữ liệu, trích xuất đặc trưng và huấn luyện mô hình Random Forest:
```bash
python run.py
```
Sau khi tiến trình chạy xong, các file mô hình tối ưu sẽ xuất hiện tại thư mục `models/` và các đồ thị trực quan sẽ được tạo sẵn tại `app/static/images/`.

### Bước 4: Khởi chạy Giao diện Web Demo
Chạy server web Flask để thử nghiệm phân loại trực tiếp trên trình duyệt:
```bash
python app/app.py
```
Mở trình duyệt web của bạn và truy cập địa chỉ: [http://127.0.0.1:5000/](http://127.0.0.1:5000/) để bắt đầu nhập thông tin sản phẩm và xem dự đoán từ mô hình học máy.

---

## 📊 Kết quả Đánh giá Mô hình
| Chỉ số (Metric) | Kết quả đạt được |
| :--- | :--- |
| **Độ chính xác (Accuracy)** | **97.13%** |
| **Weighted F1-score** | **97.05%** |
| **Weighted Precision** | **97.20%** |
| **Weighted Recall** | **97.13%** |

* Hệ thống nhận diện cực kỳ tốt ở các ngành hàng: **Mobile_Accessories** ($100\%$ precision, $99.1\%$ recall) và **Fashion** ($98.01\%$ precision, $98.81\%$ recall).
* Ngành hàng **Home_Decor** có sự giao thoa nhẹ với **Books** do một số mô tả sản phẩm tương đồng, đạt Recall ở mức $82.47\%$.

---
**Nhóm 1 - Đồ án học phần Khai phá Dữ liệu - HUIT 2026**
