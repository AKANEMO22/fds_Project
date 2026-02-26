import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import numpy as np
# import wandb  <--- Đã tắt WandB để tránh lỗi key

# --- CẤU HÌNH ---
MODEL_NAME = "vinai/phobert-base"
MAX_LEN = 128
BATCH_SIZE = 8   # Nếu máy khỏe có thể tăng lên 16
EPOCHS = 3       
LEARNING_RATE = 2e-5

# 1. CHUẨN BỊ DATASET CLASS
class ReviewsDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.df = df
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, index):
        row = self.df.iloc[index]
        text = str(row['comment'])
        label = row['label']
        
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='weighted')
    return {'accuracy': acc, 'f1': f1}

def main():
    # --- BỎ QUA ĐĂNG NHẬP WANDB ---
    print(">>> Đang chạy chế độ OFFLINE (Không dùng WandB)...")

    print(">>> Đang load dữ liệu...")
    # Load dữ liệu Review
    try:
        df = pd.read_csv('shopee_customer_reviews.csv')
    except FileNotFoundError:
        print("LỖI: Không tìm thấy file 'shopee_customer_reviews.csv'. Hãy đảm bảo file nằm cùng thư mục với code.")
        return

    # Map nhãn text sang số
    label_map = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
    
    # Lọc bỏ các dòng lỗi không có label hoặc comment
    df = df.dropna(subset=['sentiment_label', 'comment'])
    
    # Map nhãn và xử lý trường hợp nhãn lạ nếu có
    df = df[df['sentiment_label'].isin(label_map.keys())]
    df['label'] = df['sentiment_label'].map(label_map)
    
    # Chia tập train/val
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")

    # Load Tokenizer & Model
    print(">>> Đang tải PhoBERT (có thể mất vài phút lần đầu)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    # Tạo Dataset
    train_dataset = ReviewsDataset(train_df, tokenizer, MAX_LEN)
    val_dataset = ReviewsDataset(val_df, tokenizer, MAX_LEN)

    # Cấu hình huấn luyện
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="epoch",       
        save_strategy="epoch",       
        load_best_model_at_end=True, 
        learning_rate=LEARNING_RATE,
        report_to="none",  # <--- Quan trọng: Tắt báo cáo lên WandB
    )

    # Khởi tạo Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    # Bắt đầu Train
    print(">>> Bắt đầu Training...")
    trainer.train()

    # Lưu model cuối cùng
    print(">>> Đang lưu model...")
    model.save_pretrained("./phobert_sentiment_model")
    tokenizer.save_pretrained("./phobert_sentiment_model")
    
    print(">>> Hoàn tất! Model đã được lưu tại thư mục 'phobert_sentiment_model'")

if __name__ == "__main__":
    main()