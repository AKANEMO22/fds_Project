import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import os

# --- CẤU HÌNH ---
MODEL_PATH = "./phobert_sentiment_model"  # Thư mục chứa model bạn vừa train xong
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUTPUT_FILE = "final_data_for_xgboost.csv" # Tên file kết quả cuối cùng

def main():
    print(f">>> Đang chạy trên: {DEVICE}")

    # =========================================================================
    # BƯỚC 1: DÙNG PHOBERT CHẤM ĐIỂM (INFERENCE)
    # =========================================================================
    print("\n>>> BƯỚC 1: Đang dùng PhoBERT để chấm điểm Review...")
    
    # Kiểm tra xem file review gốc có không
    if not os.path.exists('shopee_customer_reviews.csv'):
        print("❌ LỖI: Không tìm thấy file 'shopee_customer_reviews.csv'.")
        return

    reviews_df = pd.read_csv('shopee_customer_reviews.csv')
    reviews_df['comment'] = reviews_df['comment'].fillna("").astype(str)

    # Load Model đã train
    print(f"    Đang tải model từ {MODEL_PATH}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
    except Exception as e:
        print(f"❌ LỖI: Không tải được model. Bạn đã chạy 'train_phobert.py' chưa? Chi tiết: {e}")
        return

    # Chạy vòng lặp chấm điểm
    all_scores = []
    model.eval()
    batch_size = 16 # Tăng tốc độ bằng cách xử lý theo lô (batch) nếu cần, ở đây viết đơn giản
    
    print("    Đang phân tích cảm xúc từng bình luận...")
    with torch.no_grad():
        for text in tqdm(reviews_df['comment'], desc="    Tiến độ"):
            # Tokenize & Predict
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding="max_length").to(DEVICE)
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            
            # Lấy xác suất của nhãn Positive (index 2 trong code train của bạn)
            # Nếu code train map: Negative=0, Neutral=1, Positive=2
            score = probs[0][2].item() 
            all_scores.append(score)
    
    reviews_df['sentiment_score'] = all_scores
    print("✅ Đã chấm điểm xong!")

    # =========================================================================
    # BƯỚC 2: TỔNG HỢP DỮ LIỆU (AGGREGATION)
    # =========================================================================
    print("\n>>> BƯỚC 2: Tổng hợp điểm cảm xúc theo Sản phẩm (Product ID)...")
    
    # Tính điểm trung bình cho từng sản phẩm
    sentiment_features = reviews_df.groupby('product_id')['sentiment_score'].mean().reset_index()
    print(f"    Đã tổng hợp được {len(sentiment_features)} sản phẩm có review.")

    # =========================================================================
    # BƯỚC 3: KẾT HỢP VỚI 2 FILE CSV CÒN LẠI (MERGE)
    # =========================================================================
    print("\n>>> BƯỚC 3: Ghép dữ liệu vào Sales và Inventory...")

    # Load 2 file kia
    try:
        sales_df = pd.read_csv('shopee_sales_history.csv')
        # Lưu ý: file inventory của bạn có dòng đầu tiên là pip install nên phải skip
        inv_df = pd.read_csv('shopee_inventory_status.csv', header=1) 
    except FileNotFoundError as e:
        print(f"❌ LỖI: Thiếu file CSV đầu vào. Chi tiết: {e}")
        return

    # 3.1. Ghép Sales với Sentiment (Ưu tiên giữ lại tất cả dòng của Sales)
    # Dùng Left Join: Nếu sản phẩm nào không có review, điểm sẽ là NaN
    final_df = pd.merge(sales_df, sentiment_features, on='product_id', how='left')

    # 3.2. Ghép tiếp với Inventory (Lấy cột current_stock)
    final_df = pd.merge(final_df, inv_df[['product_id', 'current_stock']], on='product_id', how='left')

    # 3.3. Xử lý dữ liệu thiếu (Missing Data) sau khi ghép
    print("    Đang xử lý dữ liệu thiếu...")
    
    # Nếu không có review, giả sử điểm cảm xúc là 0.5 (Trung lập)
    final_df['sentiment_score'] = final_df['sentiment_score'].fillna(0.5)
    
    # Nếu không tìm thấy kho, giả sử tồn kho bằng 0
    final_df['current_stock'] = final_df['current_stock'].fillna(0)

    # =========================================================================
    # KẾT THÚC: LƯU FILE
    # =========================================================================
    final_df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n🎉 THÀNH CÔNG! File dữ liệu cuối cùng đã được lưu tại: {OUTPUT_FILE}")
    print("    Bây giờ bạn có thể dùng file này để chạy XGBoost.")
    print("    5 dòng đầu của dữ liệu đã ghép:")
    print(final_df[['product_id', 'quantity_sold', 'sentiment_score', 'current_stock']].head())

if __name__ == "__main__":
    main()