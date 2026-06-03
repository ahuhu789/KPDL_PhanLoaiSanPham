import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.database import import_csv_to_mongodb, load_data_from_mongodb
from src.preprocessing import filter_outliers_zscore, TextPreprocessor
from src.features import FeatureExtractor
from src.model import ProductClassifierModel
from src.evaluate import evaluate_model_performance, plot_save_confusion_matrix, plot_save_feature_importance

# Đường dẫn thư mục mô hình và thư mục tĩnh cho Web App
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "app", "static", "images")

def main():
    print("======================================================================")
    print("      BẮT ĐẦU CHẠY PIPELINE ĐỒ ÁN: PHÂN LOẠI SẢN PHẨM TỰ ĐỘNG         ")
    print("======================================================================")

    # 1. Đường dẫn bộ dữ liệu gốc
    csv_path = os.path.join(os.path.dirname(__file__), "train.csv")
    if not os.path.exists(csv_path):
        print(f"[ERROR] Không tìm thấy file train.csv tại {csv_path}. Vui lòng kiểm tra lại thư mục.")
        return

    # 2. Bước 1 & 2: Import dữ liệu CSV vào MongoDB
    # Lấy mẫu 200,000 dòng để lọc được khoảng ~40,000 bản ghi sạch thuộc 4 lớp tối ưu nhất
    print("\n>>> Bước 1 & 2: Import dữ liệu từ CSV vào MongoDB...")
    import_csv_to_mongodb(csv_path, limit=200000)

    # 3. Bước 3: Tải dữ liệu từ MongoDB và Lọc ngoại lai vật lý (Z-score)
    print("\n>>> Bước 3: Tải dữ liệu từ MongoDB và áp dụng Z-score lọc ngoại lai...")
    df_raw = load_data_from_mongodb()
    
    if len(df_raw) == 0:
        print("[ERROR] Dữ liệu trong MongoDB trống. Không thể tiếp tục.")
        return
        
    df_filtered = filter_outliers_zscore(df_raw, column='PRODUCT_LENGTH', threshold=3.0)

    # 4. Bước 4: Áp dụng các quy trình tiền xử lý văn bản NLP
    print("\n>>> Bước 4: Tiến hành tiền xử lý NLP văn bản (Title & Description)...")
    preprocessor = TextPreprocessor()
    
    print("[INFO] Đang xử lý cột TITLE...")
    df_filtered['clean_TITLE'] = df_filtered['TITLE'].apply(preprocessor.preprocess)
    
    print("[INFO] Đang xử lý cột DESCRIPTION...")
    df_filtered['clean_DESCRIPTION'] = df_filtered['DESCRIPTION'].apply(preprocessor.preprocess)
    
    # Loại bỏ các dòng trống sau khi đã làm sạch văn bản
    initial_clean_len = len(df_filtered)
    df_filtered = df_filtered[
        (df_filtered['clean_TITLE'].str.strip() != "") | 
        (df_filtered['clean_DESCRIPTION'].str.strip() != "")
    ]
    print(f"[INFO] Loại bỏ {initial_clean_len - len(df_filtered)} dòng có văn bản trống sau khi làm sạch.")

    # 5. Bước 5: Phân chia tập dữ liệu và Trích xuất đặc trưng (TF-IDF + Scale)
    print("\n>>> Bước 5: Chia tập dữ liệu và Xây dựng ma trận đặc trưng TF-IDF...")
    
    # Định nghĩa nhãn (Labels) và dữ liệu đầu vào (Features)
    X = df_filtered[['clean_TITLE', 'clean_DESCRIPTION', 'PRODUCT_LENGTH', 'PRODUCT_TYPE_ID']]
    y = df_filtered['Category']
    
    # Chia train/test theo tỉ lệ 80/20 để đánh giá khách quan
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"[STAT] Kích thước tập Huấn luyện (Train set): {len(X_train_df)}")
    print(f"[STAT] Kích thước tập Kiểm thử (Test set): {len(X_test_df)}")
    
    # Khởi tạo và Huấn luyện bộ trích xuất đặc trưng trên tập Train
    feature_extractor = FeatureExtractor(max_features=5000)
    feature_extractor.fit(X_train_df)
    
    # Biến đổi (Transform) cả hai tập Train và Test
    print("[INFO] Đang biến đổi đặc trưng tập Train...")
    X_train = feature_extractor.transform(X_train_df)
    print("[INFO] Đang biến đổi đặc trưng tập Test...")
    X_test = feature_extractor.transform(X_test_df)
    
    print(f"[STAT] Kích thước ma trận đặc trưng tập Train: {X_train.shape}")
    print(f"[STAT] Kích thước ma trận đặc trưng tập Test: {X_test.shape}")

    # 6. Bước 6: Huấn luyện mô hình Random Forest
    print("\n>>> Bước 6: Huấn luyện mô hình Random Forest Classifier...")
    model_wrapper = ProductClassifierModel(n_estimators=150, max_depth=30, random_state=42)
    model_wrapper.train(X_train, y_train)

    # 7. Bước 7: Đánh giá hiệu năng và xuất biểu đồ khoa học
    print("\n>>> Bước 7: Tiến hành đánh giá hiệu năng mô hình...")
    class_names = sorted(list(y.unique()))
    
    # Đánh giá chung
    y_pred = evaluate_model_performance(model_wrapper, X_test, y_test, class_names)
    
    # Lưu biểu đồ Confusion Matrix vào thư mục tĩnh của Web Demo và báo cáo
    os.makedirs(STATIC_DIR, exist_ok=True)
    plot_save_confusion_matrix(y_test, y_pred, class_names, STATIC_DIR)
    
    # Lưu biểu đồ Feature Importance
    plot_save_feature_importance(model_wrapper.model, feature_extractor, STATIC_DIR, top_n=15)

    # 8. Lưu trữ mô hình phục vụ Web Demo
    print("\n>>> Lưu trữ mô hình và bộ trích xuất đặc trưng đã tối ưu...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    feature_extractor.save(MODEL_DIR)
    model_wrapper.save(MODEL_DIR)
    
    print("\n======================================================================")
    print("      [SUCCESS] PIPELINE ĐỒ ÁN ĐÃ CHẠY HOÀN TẤT THÀNH CÔNG!          ")
    print("======================================================================")
    print(f"Mô hình và các biểu đồ đã được lưu trữ sẵn sàng tại:")
    print(f"- Mô hình: {MODEL_DIR}")
    print(f"- Biểu đồ: {STATIC_DIR}")
    print("Bây giờ bạn có thể khởi chạy Web Demo để xem giao diện trực quan!")
    print("======================================================================")

if __name__ == "__main__":
    main()
