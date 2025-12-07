import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load model và tokenizer
MODEL_PATH = 'model/sentiment_model.keras'
TOKENIZER_PATH = 'model/tokenizer.pkl'
MAX_LEN = 150
LABELS = ['Negative', 'Neutral', 'Positive']

@st.cache_resource
def load_sentiment_model():
    return load_model(MODEL_PATH)

@st.cache_resource
def load_tokenizer():
    import os
    if not os.path.exists(TOKENIZER_PATH):
        # Nếu chưa có tokenizer.pkl, tạo lại giống train.py
        import pandas as pd
        from tensorflow.keras.preprocessing.text import Tokenizer
        file_id = "data/YoutubeCommentsDataSet.csv"
        df = pd.read_csv(file_id)
        df.columns = ['Comment', 'Sentiment']
        df.dropna(subset=['Comment', 'Sentiment'], inplace=True)
        X_train = df['Comment']
        vocab_size = 15000
        tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
        tokenizer.fit_on_texts(X_train)
        os.makedirs('model', exist_ok=True)
        with open(TOKENIZER_PATH, 'wb') as f:
            pickle.dump(tokenizer, f)
        return tokenizer
    else:
        with open(TOKENIZER_PATH, 'rb') as f:
            return pickle.load(f)

def predict_sentiment(comment, model, tokenizer):
    seq = tokenizer.texts_to_sequences([comment])
    padded = pad_sequences(seq, maxlen=MAX_LEN, padding='post', truncating='post')
    pred = model.predict(padded)
    label_idx = np.argmax(pred, axis=1)[0]
    return LABELS[label_idx], float(np.max(pred))

def main():
    st.title('YouTube Comment Sentiment Analysis')
    st.write('Nhập bình luận YouTube để dự đoán cảm xúc:')
    comment = st.text_area('Nhập bình luận tại đây', '')
    if st.button('Dự đoán cảm xúc'):
        if comment.strip() == '':
            st.warning('Vui lòng nhập bình luận!')
        else:
            model = load_sentiment_model()
            tokenizer = load_tokenizer()
            label, prob = predict_sentiment(comment, model, tokenizer)
            st.success(f'Cảm xúc dự đoán: {label} (Xác suất: {prob:.2f})')

if __name__ == '__main__':
    main()
