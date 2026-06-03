import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

def evaluate_model_performance(model, X_test, y_test, class_names):
    """Tính toán và hiển thị các chỉ số đánh giá khoa học"""
    print("\n--- Đánh Giá Hiệu Năng Mô Hình Học Máy ---")
    y_pred = model.predict(X_test)
    
    # Tính toán độ chính xác tổng thể
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[METRIC] Độ chính xác tổng thể (Accuracy): {acc*100:.2f}%")
    
    # In báo cáo phân loại chi tiết (Precision, Recall, F1-score)
    report = classification_report(y_test, y_pred, target_names=class_names)
    print("\n[METRICS] Báo cáo chi tiết theo từng lớp:")
    print(report)
    
    return y_pred

def plot_save_confusion_matrix(y_true, y_pred, class_names, save_folder):
    """Vẽ và lưu trữ ma trận nhầm lẫn (Confusion Matrix)"""
    print("\n[INFO] Đang vẽ và lưu Ma Trận Nhầm Lẫn (Confusion Matrix)...")
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    
    # Tính phần trăm để hiển thị trực quan hơn
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    plt.figure(figsize=(10, 8))
    # Sử dụng tông màu xanh biển sành điệu
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names,
                cbar=True, square=True, annot_kws={"size": 12})
    
    plt.title('Ma Trận Nhầm Lẫn - Đồ án Phân Loại Sản Phẩm', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Nhãn Dự Đoán (Predicted)', fontsize=12, labelpad=10)
    plt.ylabel('Nhãn Thực Tế (Actual)', fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, "confusion_matrix.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Đã lưu hình ảnh Ma Trận Nhầm Lẫn tại: {save_path}")

def plot_save_feature_importance(model, feature_extractor, save_folder, top_n=20):
    """Trích xuất và trực quan hóa các đặc trưng quan trọng nhất (Feature Importance)"""
    print(f"\n[INFO] Đang phân tích Tầm Quan Trọng của Đặc Trưng (Feature Importance)...")
    
    # Lấy trọng số đặc trưng từ Random Forest
    importances = model.feature_importances_
    
    # Lấy danh sách từ khóa từ TF-IDF Vectorizer
    text_features = feature_extractor.text_vectorizer.get_feature_names_out()
    
    # Danh sách các đặc trưng đầy đủ bao gồm văn bản và đặc trưng số cuối cùng (product_length)
    all_features = list(text_features) + ['product_length']
    
    # Đảm bảo kích thước trùng khớp
    if len(all_features) != len(importances):
        print(f"[WARNING] Độ dài đặc trưng ({len(all_features)}) và độ dài trọng số ({len(importances)}) không khớp. Đang cắt/bổ sung.")
        all_features = all_features[:len(importances)]
        
    # Tạo DataFrame để sắp xếp
    feat_imp_df = pd.DataFrame({
        'Feature': all_features,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print(f"\n[SUCCESS] Top {top_n} đặc trưng quan trọng nhất:")
    print(feat_imp_df.head(top_n).to_string(index=False))
    
    # Vẽ biểu đồ cột ngang
    plt.figure(figsize=(12, 8))
    top_feat = feat_imp_df.head(top_n)
    
    # Sử dụng dải màu gradient tự nhiên
    colors = sns.color_palette("viridis", top_n)
    sns.barplot(x='Importance', y='Feature', data=top_feat, palette=colors, hue='Feature', legend=False)
    
    plt.title(f'Top {top_n} Đặc Trưng Quan Trọng Nhất Trong Phân Loại Sản Phẩm', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Trọng Số Quan Trọng (Importance Score)', fontsize=12, labelpad=10)
    plt.ylabel('Đặc Trưng (Từ khóa / Thuộc tính)', fontsize=12, labelpad=10)
    plt.tight_layout()
    
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, "feature_importance.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[SUCCESS] Đã lưu hình ảnh biểu đồ Đặc Trưng Quan Trọng tại: {save_path}")
    
    # Lưu DataFrame đặc trưng quan trọng thành CSV phục vụ hiển thị trên web demo
    csv_path = os.path.join(save_folder, "feature_importance.csv")
    feat_imp_df.head(100).to_csv(csv_path, index=False)
    print(f"[SUCCESS] Đã xuất bảng dữ liệu đặc trưng quan trọng tại: {csv_path}")

if __name__ == "__main__":
    print("[INFO] Module evaluate.py đã sẵn sàng.")
