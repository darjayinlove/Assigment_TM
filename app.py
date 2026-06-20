import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import re

# --- CONFIG & LOAD ---
st.set_page_config(page_title="VibeSentiment AI", page_icon="🎭")

@st.cache_resource
def load_artifacts():
    # Load model
    model = tf.keras.models.load_model('sentiment_model_lstm.keras')
    # Load tokenizer
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    return model, tokenizer

try:
    model, tokenizer = load_artifacts()
    status_load = True
except:
    status_load = False

# --- PREPROCESSING FUNCTION ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# --- UI DESIGN ---
st.title("🎭 VibeSentiment AI")
st.markdown("Aplikasi Analisis Sentimen Teks menggunakan **Deep Learning (LSTM)**.")

if not status_load:
    st.error("Gagal memuat model/tokenizer. Pastikan file .keras dan .pickle ada di folder yang sama.")
else:
    user_input = st.text_area("Masukkan kalimat yang ingin dianalisis:",
                              placeholder="Contoh: Aplikasi ini sangat membantu saya dalam belajar!")

    if st.button("Cek Sentimen", type="primary"):
        if user_input.strip() != "":
            # 1. Preprocessing
            cleaned = clean_text(user_input)

            # 2. Tokenize & Padding
            seq = tokenizer.texts_to_sequences([cleaned])
            padded = pad_sequences(seq, maxlen=100, padding='post', truncating='post')

            # 3. Predict
            prediction = model.predict(padded)[0][0]

            # 4. Result
            st.markdown("---")
            if prediction > 0.5:
                st.success(f"### SENTIMEN: POSITIF 😊")
                st.write(f"Tingkat Kepercayaan: `{prediction*100:.2f}%`")
            else:
                st.error(f"### SENTIMEN: NEGATIF 😡")
                st.write(f"Tingkat Kepercayaan: `{(1-prediction)*100:.2f}%`")
        else:
            st.warning("Silakan masukkan teks terlebih dahulu.")

st.sidebar.info("Dibuat untuk Tugas Machine Learning - Text Mining.")
