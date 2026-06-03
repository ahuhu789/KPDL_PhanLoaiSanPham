// JavaScript for KPDL Product Classifier Web App

document.addEventListener('DOMContentLoaded', function() {
    // 1. Tab Switching Logic
    const menuItems = document.querySelectorAll('.menu-item');
    const tabContents = document.querySelectorAll('.tab-content');

    menuItems.forEach(item => {
        item.addEventListener('click', function(e) {
            e.preventDefault();
            
            // Xóa class active ở menu hiện tại
            menuItems.forEach(mi => mi.classList.remove('active'));
            // Thêm class active cho menu được click
            this.classList.add('active');
            
            // Ẩn tất cả tab content
            tabContents.forEach(tc => tc.classList.add('hidden'));
            
            // Hiển thị tab content đích
            const targetId = this.getAttribute('data-target');
            document.getElementById(targetId).classList.remove('hidden');
        });
    });

    // 2. Sample Data Generator (Lấy mẫu thử)
    const samples = [
        {
            title: "Slavery and the Founders: Race and Liberty in the Age of Jefferson",
            description: "A profound study of early American history focusing on Thomas Jefferson, slavery, and the constitutional debates surrounding liberty and race in the founding era.",
            product_length: 600.0,
            product_type_id: 123
        },
        {
            title: "Wild Bobby Straight Outta Cleveland CLE Fan | Mens Sports Long Sleeve T-Shirt, Black, Large",
            description: "Premium heavy-cotton long sleeve sports graphic tee. Machine wash cold with similar colors. 100% comfort-fit breathable fabric perfect for active wear and sports fans.",
            product_length: 1200.0,
            product_type_id: 2879
        },
        {
            title: "YES2GOOD Luxury Mirror Stand View Flip Back Case Cover for Vivo Y30",
            description: "Clear view luxury smart mirror flip stand cover for Vivo Y30. Ultimate 360-degree protection with shockproof leather base and anti-scratch screen shield.",
            product_length: 393.7,
            product_type_id: 12064
        },
        {
            title: "Looife Kitchen Still Life Canvas Wall Art, 18x12 Inch Red Wine Cup Picture Prints",
            description: "High definition modern canvas print wall art. Elegant red wine glass design perfect for kitchen, dining room, living room wall decoration. Stretched and framed ready to hang.",
            product_length: 950.0,
            product_type_id: 6548
        }
    ];

    let currentSampleIndex = 0;
    const btnSample = document.getElementById('btn-sample');
    
    if (btnSample) {
        btnSample.addEventListener('click', function() {
            const sample = samples[currentSampleIndex];
            
            document.getElementById('title').value = sample.title;
            document.getElementById('description').value = sample.description;
            document.getElementById('product_length').value = sample.product_length;
            document.getElementById('product_type_id').value = sample.product_type_id;
            
            // Xoay vòng mẫu thử
            currentSampleIndex = (currentSampleIndex + 1) % samples.length;
            
            // Tạo hiệu ứng highlight nhấp nháy khi thay đổi
            const inputs = ['title', 'description', 'product_length', 'product_type_id'];
            inputs.forEach(id => {
                const el = document.getElementById(id);
                el.style.borderColor = 'var(--purple)';
                setTimeout(() => {
                    el.style.borderColor = '';
                }, 400);
            });
        });
    }

    // 3. Form Submit and Real-time Prediction
    const predictForm = document.getElementById('predict-form');
    const resultCard = document.getElementById('prediction-result-card');
    
    if (predictForm) {
        predictForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const submitBtn = predictForm.querySelector('button[type="submit"]');
            const originalBtnHtml = submitBtn.innerHTML;
            
            // Trạng thái Loading
            submitBtn.disabled = true;
            submitBtn.innerHTML = '<i class="fa-solid fa-circle-notch animate-spin"></i> Đang phân tích...';
            
            const payload = {
                title: document.getElementById('title').value.trim(),
                description: document.getElementById('description').value.trim(),
                product_length: document.getElementById('product_length').value.trim(),
                product_type_id: parseInt(document.getElementById('product_type_id').value.trim() || 0)
            };
            
            // Gửi AJAX POST request tới Flask Backend API
            fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(payload)
            })
            .then(response => {
                if (!response.ok) {
                    throw new Error("Lỗi mạng hoặc server không phản hồi.");
                }
                return response.json();
            })
            .then(res => {
                if (res.success) {
                    displayResult(res);
                } else {
                    alert("Lỗi phân loại: " + res.error);
                }
            })
            .catch(error => {
                console.error("Error:", error);
                alert("Đã xảy ra lỗi kết nối: " + error.message);
            })
            .finally(() => {
                submitBtn.disabled = false;
                submitBtn.innerHTML = originalBtnHtml;
            });
        });
    }

    // 4. Render Prediction Result to UI
    function displayResult(res) {
        // Xóa class empty
        resultCard.classList.remove('empty');
        
        // Ẩn placeholder, hiện nội dung active
        resultCard.querySelector('.result-placeholder').classList.add('hidden');
        const activeContent = resultCard.querySelector('.result-active-content');
        activeContent.classList.remove('hidden');
        activeContent.classList.add('animate-fade-in');
        
        // Cập nhật tên nhãn
        document.getElementById('result-category-name').textContent = res.prediction_vi;
        
        // Cập nhật độ tin cậy
        const confPercent = (res.confidence * 100).toFixed(1) + '%';
        document.getElementById('result-confidence').textContent = confPercent;
        document.getElementById('result-progress-fill').style.width = confPercent;
        
        // Cập nhật biểu tượng nhãn tương ứng (Category Icon)
        const iconEl = document.getElementById('result-cat-icon');
        iconEl.className = 'category-icon'; // Reset
        
        let iconClass = 'fa-box';
        let gradClass = 'grad-default';
        
        if (res.prediction === 'Books') {
            iconClass = 'fa-book-open';
            iconEl.style.background = 'linear-gradient(135deg, #a78bfa, #8b5cf6)'; // Tím
            iconEl.style.boxShadow = '0 0 15px rgba(139, 92, 246, 0.4)';
        } else if (res.prediction === 'Fashion') {
            iconClass = 'fa-shirt';
            iconEl.style.background = 'linear-gradient(135deg, #ec4899, #db2777)'; // Hồng
            iconEl.style.boxShadow = '0 0 15px rgba(236, 72, 153, 0.4)';
        } else if (res.prediction === 'Mobile_Accessories') {
            iconClass = 'fa-mobile-screen-button';
            iconEl.style.background = 'linear-gradient(135deg, #3b82f6, #06b6d4)'; // Xanh dương
            iconEl.style.boxShadow = '0 0 15px rgba(59, 130, 246, 0.4)';
        } else if (res.prediction === 'Home_Decor') {
            iconClass = 'fa-house-chimney-window';
            iconEl.style.background = 'linear-gradient(135deg, #10b981, #059669)'; // Xanh lá
            iconEl.style.boxShadow = '0 0 15px rgba(16, 185, 129, 0.4)';
        }
        
        iconEl.innerHTML = `<i class="fa-solid ${iconClass}"></i>`;
        
        // Hiển thị phân khối xác suất
        const probList = document.getElementById('prob-list');
        probList.innerHTML = '';
        
        const translation = {
            'Books': 'Sách & Ấn phẩm',
            'Fashion': 'Thời trang & Quần áo',
            'Mobile_Accessories': 'Phụ kiện Điện thoại',
            'Home_Decor': 'Nhà cửa & Đời sống'
        };
        
        // Sắp xếp xác suất để vẽ bar
        Object.entries(res.probabilities)
            .sort((a, b) => b[1] - a[1])
            .forEach(([cat, val]) => {
                const percent = (val * 100).toFixed(1) + '%';
                
                // Xác định màu của thanh xác suất
                let barColor = 'var(--purple)';
                if (cat === 'Books') barColor = '#8b5cf6';
                if (cat === 'Fashion') barColor = '#ec4899';
                if (cat === 'Mobile_Accessories') barColor = '#3b82f6';
                if (cat === 'Home_Decor') barColor = '#10b981';
                
                const rowHtml = `
                    <div class="prob-row">
                        <div class="prob-info">
                            <span class="prob-label">${translation[cat] || cat}</span>
                            <span class="prob-percent">${percent}</span>
                        </div>
                        <div class="prob-bar-container">
                            <div class="prob-bar-fill" style="width: ${percent}; background-color: ${barColor}"></div>
                        </div>
                    </div>
                `;
                probList.insertAdjacentHTML('beforeend', rowHtml);
            });
            
        // Hiển thị Token sau NLP
        const titleTokensList = document.getElementById('title-tokens');
        const descTokensList = document.getElementById('desc-tokens');
        
        titleTokensList.innerHTML = '';
        descTokensList.innerHTML = '';
        
        if (res.clean_title) {
            res.clean_title.split(' ').forEach(token => {
                if (token.trim()) {
                    titleTokensList.insertAdjacentHTML('beforeend', `<span class="token-pill">${token}</span>`);
                }
            });
        } else {
            titleTokensList.innerHTML = '<span class="text-muted" style="font-size: 11px;">Không có token</span>';
        }
        
        if (res.clean_description) {
            res.clean_description.split(' ').slice(0, 15).forEach(token => {
                if (token.trim()) {
                    descTokensList.insertAdjacentHTML('beforeend', `<span class="token-pill">${token}</span>`);
                }
            });
            if (res.clean_description.split(' ').length > 15) {
                descTokensList.insertAdjacentHTML('beforeend', `<span class="token-pill">...</span>`);
            }
        } else {
            descTokensList.innerHTML = '<span class="text-muted" style="font-size: 11px;">Không có token</span>';
        }
    }
    
    // Add dynamic spinner styling to CSS on the fly
    const style = document.createElement('style');
    style.innerHTML = `
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        .animate-spin {
            animation: spin 1s linear infinite;
            display: inline-block;
        }
    `;
    document.head.appendChild(style);
});
