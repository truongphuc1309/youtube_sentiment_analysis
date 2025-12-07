import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, precision_recall_fscore_support
from tensorflow.keras.regularizers import l2

# --- 0. Tham số Cấu hình ---
# ĐƯỜNG DẪN TỚI TỆP GLOVE
EMBEDDING_FILE_PATH = 'glove.6B.300d.txt'
MODEL_SAVE_PATH = 'model/sentiment_model.keras'

# Tham số mô hình
vocab_size = 15000
embedding_dim = 300 # Phải khớp với kích thước của GloVe (ví dụ: 300d)
max_len = 150
num_epochs = 20 # Tăng số epoch, nhưng Early Stopping sẽ quản lý việc dừng

# --- 1. Tải Dữ liệu & Tiền xử lý (Giữ nguyên) ---
file_id = "data/YoutubeCommentsDataSet.csv"
try:
    df = pd.read_csv(file_id)
except Exception:
    df = pd.read_csv(f"uploaded:{file_id}")

df.columns = ['Comment', 'Sentiment']
df.dropna(subset=['Comment', 'Sentiment'], inplace=True)
le = LabelEncoder()
df['Sentiment_Encoded'] = le.fit_transform(df['Sentiment'])
X_train, X_test, y_train, y_test = train_test_split(
    df['Comment'], df['Sentiment_Encoded'], test_size=0.2, random_state=42, stratify=df['Sentiment_Encoded']
)

# Tokenizer và Padding
tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)
word_index = tokenizer.word_index # Cần cho bước GloVe

training_sequences = tokenizer.texts_to_sequences(X_train)
testing_sequences = tokenizer.texts_to_sequences(X_test)
X_train_padded = pad_sequences(training_sequences, maxlen=max_len, padding='post', truncating='post')
X_test_padded = pad_sequences(testing_sequences, maxlen=max_len, padding='post', truncating='post')
y_train_arr = np.array(y_train)
y_test_arr = np.array(y_test)

# --- 2. Xử lý GloVe Embeddings ---
print(f"Bắt đầu xây dựng Ma trận Nhúng từ (Embedding Matrix)...")

embeddings_index = {}
if os.path.exists(EMBEDDING_FILE_PATH):
    try:
        # Đọc tệp GloVe
        with open(EMBEDDING_FILE_PATH, encoding='utf8') as f:
            for line in f:
                values = line.split()
                word = values[0]
                coefs = np.asarray(values[1:], dtype='float32')
                embeddings_index[word] = coefs
        
        # Tạo Ma trận Nhúng (Embedding Matrix)
        embedding_matrix = np.zeros((vocab_size, embedding_dim))
        num_words_found = 0
        for word, i in word_index.items():
            if i < vocab_size:
                embedding_vector = embeddings_index.get(word)
                if embedding_vector is not None:
                    embedding_matrix[i] = embedding_vector
                    num_words_found += 1
        
        print(f"  -> Đã tìm thấy {num_words_found} / {vocab_size} từ trong tệp {EMBEDDING_FILE_PATH}")
        use_pretrained_embeddings = True
    except Exception as e:
        print(f"  [CẢNH BÁO]: Lỗi khi đọc tệp GloVe: {e}. Sẽ sử dụng Embedding ngẫu nhiên.")
        use_pretrained_embeddings = False
else:
    print(f"  [CẢNH BÁO]: Tệp {EMBEDDING_FILE_PATH} không tồn tại. Sẽ sử dụng Embedding ngẫu nhiên.")
    use_pretrained_embeddings = False

# --- 3. Xây dựng Mô hình Bi-LSTM với GloVe ---
num_classes = len(le.classes_)

model = Sequential([
    # Lớp Embedding: Sử dụng pre-trained weights và khóa không cho huấn luyện lại
    Embedding(
        vocab_size, 
        embedding_dim, 
        input_length=max_len,
        weights=[embedding_matrix] if use_pretrained_embeddings else None, # Gán GloVe
        trainable=False if use_pretrained_embeddings else True # Khóa lại
    ),
    Dropout(0.4),
    Bidirectional(LSTM(128, return_sequences=True)),
    Dropout(0.4),
    Bidirectional(LSTM(64)),
    Dropout(0.4),
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.4),
    Dense(num_classes, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()
print("-" * 30)

# --- 4. Huấn luyện Mô hình với Callbacks ---

# Khởi tạo Callbacks
callbacks_list = [
    # Dừng sớm nếu val_loss không cải thiện sau 5 epoch
    EarlyStopping(monitor='val_loss', patience=5, verbose=1, restore_best_weights=True), 
    
    # Lưu mô hình có val_accuracy tốt nhất
    ModelCheckpoint(MODEL_SAVE_PATH, monitor='val_accuracy', save_best_only=True, mode='max', verbose=1)
]

print("Bắt đầu huấn luyện với Early Stopping và Model Checkpoint...")
history = model.fit(
    X_train_padded,
    y_train_arr,
    epochs=num_epochs,
    validation_data=(X_test_padded, y_test_arr),
    verbose=1,
    callbacks=callbacks_list # Thêm callbacks
)
print("-" * 30)

# --- 5. Đánh giá Mô hình và Lưu trữ ---

# Tải mô hình tốt nhất đã được lưu bởi ModelCheckpoint
try:
    best_model = load_model(MODEL_SAVE_PATH)
except:
    # Nếu không tải được (do ModelCheckpoint chưa kịp lưu hoặc lỗi), dùng model hiện tại
    best_model = model

print(f"\nSử dụng mô hình tốt nhất (đã lưu tại {MODEL_SAVE_PATH}) để đánh giá...")

# Dự đoán
y_pred_proba = best_model.predict(X_test_padded)
y_pred = np.argmax(y_pred_proba, axis=1)

target_names = le.classes_

# Báo cáo Phân loại
print("\n## Báo cáo Phân loại (Classification Report) Sau Cải tiến ##")
print(classification_report(y_test_arr, y_pred, target_names=target_names))

# Tổng quan
precision, recall, f1_score, _ = precision_recall_fscore_support(y_test_arr, y_pred, average='weighted')

print("-" * 30)
print(f"Tổng quan các độ đo (Trọng số) của Mô hình Tốt nhất:")
print(f"Precision (Độ chính xác): {precision:.4f}")
print(f"Recall (Độ nhạy):         {recall:.4f}")
print(f"F1-Score:                 {f1_score:.4f}")