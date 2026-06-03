import re
import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Tự động tải các tài nguyên NLTK cần thiết nếu chưa có
print("[INFO] Đang kiểm tra và tải tài nguyên NLTK...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Thêm một số stop-words phổ biến trong e-commerce để tối ưu hóa đặc trưng
        ecommerce_stops = {'product', 'item', 'brand', 'new', 'free', 'shipping', 'compatible', 'features', 'quality'}
        self.stop_words.update(ecommerce_stops)

    def clean_text(self, text):
        """Làm sạch văn bản thô: loại bỏ tag HTML, ký tự đặc biệt, số và chuyển về chữ thường"""
        if not isinstance(text, str):
            return ""
        # Loại bỏ các thẻ HTML nếu có
        text = re.sub(r'<[^>]+>', ' ', text)
        # Loại bỏ ký tự đặc biệt và chữ số, giữ lại chữ cái tiếng Anh và khoảng trắng
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Chuyển thành chữ thường và rút gọn khoảng trắng thừa
        text = text.lower().strip()
        text = re.sub(r'\s+', ' ', text)
        return text

    def preprocess(self, text):
        """Quy trình NLP đầy đủ: Làm sạch -> Phân tách từ -> Loại bỏ stop-words -> Chuẩn hóa Lemmatization"""
        cleaned = self.clean_text(text)
        if not cleaned:
            return ""
        
        # Phân tách từ (Tokenization)
        tokens = word_tokenize(cleaned)
        
        # Loại bỏ stop-words và chuẩn hóa từ (Lemmatization)
        processed_tokens = [
            self.lemmatizer.lemmatize(token)
            for token in tokens
            if token not in self.stop_words and len(token) > 2  # Bỏ các từ quá ngắn (< 3 ký tự)
        ]
        
        return " ".join(processed_tokens)

def filter_outliers_zscore(df, column='PRODUCT_LENGTH', threshold=3.0):
    """
    Lọc bỏ các giá trị ngoại lai cho thuộc tính số dựa trên phương pháp Z-score.
    Công thức: Z = (X - Mean) / Std
    """
    print(f"\n[INFO] Bắt đầu lọc ngoại lai Z-score cho thuộc tính vật lý: {column}")
    
    # Sao chép dataframe để tránh thay đổi bản gốc ngoài ý muốn
    df_clean = df.copy()
    
    # Loại bỏ các giá trị <= 0 trước khi tính Z-score để tránh dữ liệu lỗi vật lý
    initial_count = len(df_clean)
    df_clean = df_clean[df_clean[column] > 0]
    invalid_count = initial_count - len(df_clean)
    if invalid_count > 0:
        print(f"[WARNING] Đã loại bỏ {invalid_count} bản ghi có giá trị vật lý {column} <= 0.")
    
    # Tính Mean và Std
    mean_val = df_clean[column].mean()
    std_val = df_clean[column].std()
    
    print(f"[STAT] Trung bình (Mean) của {column}: {mean_val:.2f}")
    print(f"[STAT] Độ lệch chuẩn (Std) của {column}: {std_val:.2f}")
    
    # Tính Z-score
    df_clean['z_score'] = (df_clean[column] - mean_val) / std_val
    
    # Lọc theo ngưỡng threshold
    outliers = df_clean[np.abs(df_clean['z_score']) > threshold]
    df_final = df_clean[np.abs(df_clean['z_score']) <= threshold].copy()
    
    print(f"[STAT] Số lượng bản ghi ngoại lai phát hiện (|Z| > {threshold}): {len(outliers)}")
    print(f"[STAT] Giá trị {column} lớn nhất của ngoại lai: {outliers[column].max() if len(outliers) > 0 else 'N/A'}")
    print(f"[STAT] Giá trị {column} nhỏ nhất của ngoại lai: {outliers[column].min() if len(outliers) > 0 else 'N/A'}")
    print(f"[SUCCESS] Số lượng bản ghi sạch sau lọc Z-score: {len(df_final)} ({len(df_final)/initial_count*100:.2f}%)")
    
    # Xóa cột phụ z_score trước khi trả về
    df_final = df_final.drop(columns=['z_score'])
    return df_final

if __name__ == "__main__":
    # Test bộ tiền xử lý NLP
    preprocessor = TextPreprocessor()
    test_text = "<b>Premium Soft Silicone Case</b> for iPhone 13 Pro Max - 100% Water-proof & Shockproof features! Brand New item."
    print("\n--- Test NLP Preprocessing ---")
    print("Văn bản gốc:", test_text)
    print("Sau tiền xử lý:", preprocessor.preprocess(test_text))
