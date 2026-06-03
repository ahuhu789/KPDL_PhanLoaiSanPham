import os
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import time

class ProductClassifierModel:
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,  # Sử dụng tất cả nhân CPU để tăng tốc độ huấn luyện
            class_weight='balanced'  # Cân bằng trọng số lớp tự động để xử lý lệch nhãn
        )

    def train(self, X_train, y_train):
        """Huấn luyện mô hình Random Forest"""
        print(f"\n[INFO] Đang bắt đầu huấn luyện mô hình Random Forest...")
        start_time = time.time()
        self.model.fit(X_train, y_train)
        duration = time.time() - start_time
        print(f"[SUCCESS] Đã hoàn thành huấn luyện mô hình trong {duration:.2f} giây.")

    def tune_hyperparameters(self, X_train, y_train):
        """
        Tinh chỉnh siêu tham số sử dụng GridSearchCV.
        Vì tài nguyên máy cá nhân có hạn, chúng ta sẽ tối ưu các tham số quan trọng nhất.
        """
        print("\n[INFO] Đang bắt đầu quá trình tinh chỉnh siêu tham số (GridSearchCV)...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [20, 40, None],
            'min_samples_split': [2, 5]
        }
        
        # Thiết lập GridSearchCV với 3-fold Cross Validation
        grid_search = GridSearchCV(
            estimator=RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced'),
            param_grid=param_grid,
            cv=3,
            scoring='f1_weighted',
            n_jobs=-1,
            verbose=2
        )
        
        start_time = time.time()
        grid_search.fit(X_train, y_train)
        duration = time.time() - start_time
        
        print(f"[SUCCESS] Đã hoàn thành tinh chỉnh trong {duration:.2f} giây.")
        print(f"[BEST PARAM] Các tham số tối ưu nhất: {grid_search.best_params_}")
        print(f"[BEST SCORE] F1-Score tốt nhất (CV): {grid_search.best_score_:.4f}")
        
        # Gán mô hình tốt nhất cho thuộc tính model
        self.model = grid_search.best_estimator_

    def predict(self, X):
        """Dự đoán nhãn nhóm cấp 1"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """Dự đoán xác suất phân loại của từng nhãn"""
        return self.model.predict_proba(X)

    def save(self, folder_path):
        """Lưu trữ mô hình đã huấn luyện thành file joblib"""
        os.makedirs(folder_path, exist_ok=True)
        model_path = os.path.join(folder_path, "random_forest_model.joblib")
        joblib.dump(self.model, model_path)
        print(f"[SUCCESS] Đã lưu mô hình học máy thành công tại: {model_path}")

    def load(self, folder_path):
        """Tải mô hình học máy đã được huấn luyện"""
        model_path = os.path.join(folder_path, "random_forest_model.joblib")
        self.model = joblib.load(model_path)
        print(f"[SUCCESS] Đã tải thành công mô hình học máy từ: {model_path}")

if __name__ == "__main__":
    print("[INFO] Module model.py đã sẵn sàng.")
