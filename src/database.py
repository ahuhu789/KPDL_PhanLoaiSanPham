import pandas as pd
from pymongo import MongoClient, ASCENDING
import sys
import os

# Cổng kết nối MongoDB mặc định
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "kpdl_db"
COLLECTION_NAME = "products"

# Định nghĩa ánh xạ từ PRODUCT_TYPE_ID sang Nhóm cấp 1 (Category Level 1)
CATEGORY_MAPPING = {
    # Books (Sách & Ấn phẩm)
    1: 'Books',
    123: 'Books',
    6104: 'Books',
    99: 'Books',
    129: 'Books',
    40: 'Books',
    23: 'Books',
    
    # Fashion (Thời trang & Quần áo & Giày dép)
    2879: 'Fashion',
    2986: 'Fashion',
    2916: 'Fashion',
    3297: 'Fashion',
    
    # Mobile Accessories (Phụ kiện điện thoại & Linh kiện)
    12064: 'Mobile_Accessories',
    2211: 'Mobile_Accessories',
    12556: 'Mobile_Accessories',
    
    # Home Decor & Kitchen (Nhà cửa & Đời sống & Đồ trang trí)
    6548: 'Home_Decor',
    1557: 'Home_Decor',
    6: 'Home_Decor',
    1396: 'Home_Decor'
}

def get_mongodb_client():
    """Thiết lập kết nối với MongoDB"""
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        # Kiểm tra kết nối
        client.server_info()
        return client
    except Exception as e:
        print(f"[ERROR] Không thể kết nối với MongoDB tại {MONGO_URI}. Lỗi: {e}")
        sys.exit(1)

def import_csv_to_mongodb(csv_path, limit=200000):
    """
    Đọc dữ liệu từ train.csv, lọc theo top PRODUCT_TYPE_ID đã ánh xạ,
    thêm nhãn nhóm cấp 1 (Category) và import vào MongoDB.
    """
    print(f"\n[INFO] Đang kết nối tới MongoDB...")
    client = get_mongodb_client()
    db = client[DB_NAME]
    col = db[COLLECTION_NAME]
    
    # Xóa collection cũ nếu tồn tại để làm mới dữ liệu
    print(f"[INFO] Đang làm mới collection '{COLLECTION_NAME}'...")
    col.drop()
    
    print(f"[INFO] Đang đọc tối đa {limit} dòng từ file {csv_path}...")
    try:
        # Đọc dữ liệu theo chunk để tránh tràn RAM
        chunks = []
        chunk_size = 50000
        for chunk in pd.read_csv(csv_path, nrows=limit, chunksize=chunk_size):
            chunks.append(chunk)
        df = pd.concat(chunks, axis=0)
        print(f"[SUCCESS] Đã đọc thành công {len(df)} dòng.")
    except Exception as e:
        print(f"[ERROR] Không thể đọc file CSV. Lỗi: {e}")
        sys.exit(1)
        
    print("[INFO] Đang tiến hành tiền lọc dữ liệu và gắn nhãn nhóm cấp 1...")
    
    # Lọc các dòng có PRODUCT_TYPE_ID nằm trong danh mục mapping của chúng ta
    allowed_ids = list(CATEGORY_MAPPING.keys())
    df_filtered = df[df['PRODUCT_TYPE_ID'].isin(allowed_ids)].copy()
    
    # Gắn nhãn nhóm cấp 1
    df_filtered['Category'] = df_filtered['PRODUCT_TYPE_ID'].map(CATEGORY_MAPPING)
    
    # Xử lý các giá trị khuyết thiếu ban đầu
    df_filtered = df_filtered.dropna(subset=['TITLE'])
    df_filtered['BULLET_POINTS'] = df_filtered['BULLET_POINTS'].fillna('')
    df_filtered['DESCRIPTION'] = df_filtered['DESCRIPTION'].fillna('')
    
    print(f"[INFO] Dữ liệu sau khi lọc nhãn sạch còn lại: {len(df_filtered)} bản ghi.")
    print(df_filtered['Category'].value_counts())
    
    # Chuyển đổi DataFrame thành list các dictionary để insert vào MongoDB
    records = df_filtered.to_dict(orient='records')
    
    print(f"[INFO] Đang import {len(records)} bản ghi vào MongoDB...")
    col.insert_many(records)
    print(f"[SUCCESS] Đã import thành công dữ liệu vào MongoDB!")
    
    # Tạo Index trên PRODUCT_ID để tối ưu hóa truy vấn sau này
    col.create_index([("PRODUCT_ID", ASCENDING)])
    print("[INFO] Đã tạo index thành công trên trường PRODUCT_ID.")
    
    client.close()

def load_data_from_mongodb():
    """Tải toàn bộ dữ liệu đã được gán nhãn từ MongoDB lên Pandas DataFrame"""
    print("[INFO] Đang lấy dữ liệu từ MongoDB...")
    client = get_mongodb_client()
    db = client[DB_NAME]
    col = db[COLLECTION_NAME]
    
    cursor = col.find({}, {
        "_id": 0, 
        "PRODUCT_ID": 1, 
        "TITLE": 1, 
        "BULLET_POINTS": 1, 
        "DESCRIPTION": 1, 
        "PRODUCT_TYPE_ID": 1, 
        "PRODUCT_LENGTH": 1,
        "Category": 1
    })
    
    df = pd.DataFrame(list(cursor))
    client.close()
    
    print(f"[SUCCESS] Tải thành công {len(df)} bản ghi từ MongoDB.")
    return df

if __name__ == "__main__":
    # Test kết nối và import dữ liệu
    csv_path = r"c:\Users\ngocv\Desktop\KPDL\train.csv"
    if os.path.exists(csv_path):
        import_csv_to_mongodb(csv_path, limit=200000)
    else:
        print(f"[ERROR] Không tìm thấy file dữ liệu tại {csv_path}")
