import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
import joblib
import os

class FeatureExtractor:
    def __init__(self, max_features=5000):
        self.max_features = max_features
        # Vectorizer cho văn bản kết hợp từ Title và Description
        self.text_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),  # Sử dụng cả từ đơn (unigram) và cụm 2 từ (bigram)
            min_df=2,
            sublinear_tf=True   # Áp dụng chuẩn hóa log-scaling cho tần số từ để tránh bias từ dài
        )
        # Scaler cho đặc trưng vật lý product_length
        self.num_scaler = StandardScaler()

    def fit(self, df):
        """Học từ vựng TF-IDF và tham số tỷ lệ của đặc trưng số từ tập huấn luyện"""
        print("\n[INFO] Đang kết hợp văn bản Title và Description...")
        # Kết hợp Title và Description đã làm sạch
        combined_text = df['clean_TITLE'] + " " + df['clean_DESCRIPTION']
        
        print(f"[INFO] Đang huấn luyện TF-IDF Vectorizer với max_features={self.max_features}...")
        self.text_vectorizer.fit(combined_text)
        
        print("[INFO] Đang huấn luyện Scaler cho PRODUCT_LENGTH...")
        lengths = df[['PRODUCT_LENGTH']].values
        self.num_scaler.fit(lengths)
        print("[SUCCESS] Đã hoàn thành quá trình fit đặc trưng!")

    def transform(self, df):
        """Biến đổi DataFrame thành ma trận đặc trưng kết hợp (Text + Numerical)"""
        combined_text = df['clean_TITLE'] + " " + df['clean_DESCRIPTION']
        
        # Biến đổi văn bản sang ma trận thưa TF-IDF
        text_features = self.text_vectorizer.transform(combined_text)
        
        # Chuẩn hóa đặc trưng số PRODUCT_LENGTH
        lengths = df[['PRODUCT_LENGTH']].values
        scaled_lengths = self.num_scaler.transform(lengths)
        
        # Chuyển đổi scaled_lengths thành ma trận thưa để ghép với TF-IDF
        num_features = csr_matrix(scaled_lengths)
        
        # Ghép đặc trưng văn bản (TF-IDF) và đặc trưng số (product_length)
        # Kết quả là một ma trận đặc trưng kết hợp rất tối ưu
        combined_features = hstack([text_features, num_features])
        return combined_features

    def save(self, folder_path):
        """Lưu trữ các bộ trích xuất đặc trưng đã fit phục vụ ứng dụng demo"""
        os.makedirs(folder_path, exist_ok=True)
        joblib.dump(self.text_vectorizer, os.path.join(folder_path, "text_vectorizer.joblib"))
        joblib.dump(self.num_scaler, os.path.join(folder_path, "num_scaler.joblib"))
        print(f"[SUCCESS] Đã lưu bộ trích xuất đặc trưng vào thư mục: {folder_path}")

    def load(self, folder_path):
        """Tải các bộ trích xuất đặc trưng đã lưu"""
        self.text_vectorizer = joblib.load(os.path.join(folder_path, "text_vectorizer.joblib"))
        self.num_scaler = joblib.load(os.path.join(folder_path, "num_scaler.joblib"))
        print(f"[SUCCESS] Đã tải thành công các bộ trích xuất đặc trưng từ: {folder_path}")

if __name__ == "__main__":
    # Test nhanh bộ ghép đặc trưng giả lập
    test_data = pd.DataFrame({
        'clean_TITLE': ['red cotton dress for women', 'protective back case for vivo'],
        'clean_DESCRIPTION': ['beautiful maxi evening gown', 'silicone clear back cover shockproof'],
        'PRODUCT_LENGTH': [1500.0, 150.0]
    })
    
    extractor = FeatureExtractor(max_features=10)
    extractor.fit(test_data)
    features = extractor.transform(test_data)
    print("\n--- Test Feature Extraction ---")
    print("Ma trận đặc trưng ghép (dạng thưa):")
    print(features.toarray())
    print("Kích thước ma trận đặc trưng:", features.shape)
