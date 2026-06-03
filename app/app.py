from flask import Flask, render_template, request, jsonify
import os
import sys
import pandas as pd
import numpy as np

# Thêm thư mục gốc vào path để có thể import các module trong src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import TextPreprocessor
from src.features import FeatureExtractor
from src.model import ProductClassifierModel

app = Flask(__name__)

# Cấu hình đường dẫn mô hình
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models'))

# Biến toàn cục chứa mô hình và bộ trích xuất
model_wrapper = None
feature_extractor = None
preprocessor = None
model_loaded = False

def load_models():
    """Tải mô hình và bộ trích xuất đặc trưng đã lưu"""
    global model_wrapper, feature_extractor, preprocessor, model_loaded
    try:
        if os.path.exists(os.path.join(MODEL_DIR, "random_forest_model.joblib")):
            preprocessor = TextPreprocessor()
            
            feature_extractor = FeatureExtractor()
            feature_extractor.load(MODEL_DIR)
            
            model_wrapper = ProductClassifierModel()
            model_wrapper.load(MODEL_DIR)
            
            model_loaded = True
            print("[SUCCESS] Đã tải thành công toàn bộ mô hình và bộ trích xuất cho Web Demo!")
        else:
            print("[WARNING] Không tìm thấy file mô hình. Vui lòng chạy python run.py trước.")
            model_loaded = False
    except Exception as e:
        print(f"[ERROR] Lỗi khi tải mô hình: {e}")
        model_loaded = False

@app.route('/')
def home():
    """Trang chủ hiển thị giao diện phân loại sản phẩm"""
    # Tải lại mô hình nếu trước đó chưa tải được (ví dụ: vừa chạy huấn luyện xong)
    if not model_loaded:
        load_models()
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint xử lý phân loại sản phẩm"""
    global model_wrapper, feature_extractor, preprocessor, model_loaded
    
    if not model_loaded:
        return jsonify({
            'success': False, 
            'error': 'Mô hình chưa được huấn luyện. Vui lòng chạy file run.py trước.'
        }), 500
        
    try:
        data = request.json
        title = data.get('title', '').strip()
        description = data.get('description', '').strip()
        product_length = data.get('product_length', '')
        product_type_id = data.get('product_type_id', 0)
        
        # Kiểm tra dữ liệu đầu vào tối thiểu
        if not title:
            return jsonify({'success': False, 'error': 'Vui lòng cung cấp tiêu đề sản phẩm.'}), 400
            
        try:
            length_val = float(product_length) if product_length else 0.0
            if length_val <= 0:
                length_val = 600.0  # Giá trị mặc định (median) nếu không hợp lệ
        except ValueError:
            length_val = 600.0
            
        # 1. Tiền xử lý NLP cho đầu vào thời gian thực
        clean_title = preprocessor.preprocess(title)
        clean_description = preprocessor.preprocess(description)
        
        # Tạo dataframe cho một mẫu duy nhất để tận dụng hàm transform
        sample_df = pd.DataFrame({
            'clean_TITLE': [clean_title],
            'clean_DESCRIPTION': [clean_description],
            'PRODUCT_LENGTH': [length_val]
        })
        
        # 2. Trích xuất đặc trưng
        sample_features = feature_extractor.transform(sample_df)
        
        # 3. Dự đoán nhãn
        pred_label = model_wrapper.predict(sample_features)[0]
        
        # 4. Tính xác suất cho từng nhãn
        proba = model_wrapper.predict_proba(sample_features)[0]
        class_names = model_wrapper.model.classes_
        
        # Định dạng kết quả xác suất phân phối
        probabilities = {}
        for cls, p in zip(class_names, proba):
            probabilities[cls] = float(p)
            
        # Sắp xếp xác suất giảm dần
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        
        # Lấy nhãn có xác suất cao nhất và độ tự tin
        best_class, confidence = sorted_probs[0]
        
        # Bản dịch nhãn sang tiếng Việt để hiển thị giao diện thân thiện
        translation = {
            'Books': 'Sách & Ấn phẩm',
            'Fashion': 'Thời trang & Quần áo',
            'Mobile_Accessories': 'Phụ kiện Điện thoại',
            'Home_Decor': 'Nhà cửa & Đời sống'
        }
        
        return jsonify({
            'success': True,
            'prediction': best_class,
            'prediction_vi': translation.get(best_class, best_class),
            'confidence': confidence,
            'probabilities': probabilities,
            'clean_title': clean_title,
            'clean_description': clean_description
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'Lỗi hệ thống khi dự đoán: {str(e)}'}), 500

@app.route('/stats', methods=['GET'])
def stats():
    """API endpoint trả về dữ liệu độ quan trọng đặc trưng từ file CSV đã lưu"""
    csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'static', 'images', 'feature_importance.csv'))
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path).head(15)
            # Trả về dạng danh sách để JS vẽ biểu đồ
            data = df.to_dict(orient='records')
            return jsonify({'success': True, 'data': data})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 500
    else:
        return jsonify({'success': False, 'error': 'Chưa có dữ liệu thống kê đặc trưng.'}), 404

if __name__ == '__main__':
    # Tải mô hình khi khởi động ứng dụng
    load_models()
    # Chạy trên tất cả các interface mạng tại cổng 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
