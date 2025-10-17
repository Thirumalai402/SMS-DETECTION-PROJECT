import streamlit as st
import pandas as pd
import os
import string
import pickle

# Set colorful Streamlit theme using markdown and emojis
st.set_page_config(
    page_title="📱 SMS Spam Detector",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(135deg, #f8ffae 0%, #43c6ac 100%);
    }
    .stTextArea textarea {
        background-color: #fffbe7 !important;
        color: #222 !important;
        font-size: 1.1em !important;
        border-radius: 10px !important;
    }
    .stButton>button {
        color: white !important;
        background: linear-gradient(90deg, #ff5858 0%, #f09819 100%) !important;
        border-radius: 8px !important;
        font-size: 1.1em !important;
        font-weight: bold !important;
        padding: 0.5em 2em !important;
    }
    .stMarkdown h1 {
        color: #ff5858;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)

@st.cache_data
def load_and_preprocess_data(data_path):
    try:
        csv_file_name = 'spam_sms.csv'
        data_file = os.path.join(data_path, csv_file_name)
        df = pd.read_csv(data_file, encoding='latin-1')
        if 'v1' in df.columns and 'v2' in df.columns:
            df = df.rename(columns={'v1': 'label', 'v2': 'message'})
            unnamed_cols = [col for col in df.columns if 'Unnamed' in col]
            df = df.drop(columns=unnamed_cols, errors='ignore')
        df.dropna(inplace=True)
        df.drop_duplicates(inplace=True)
        df['label_num'] = df.label.map({'ham': 0, 'spam': 1})
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}. Please ensure 'spam_sms.csv' is in the specified path.")
        return pd.DataFrame()

@st.cache_resource
def load_model_and_vectorizer():
    with open('rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# Load data and model
path_to_data = "."
df_data = load_and_preprocess_data(path_to_data)

if not df_data.empty:
    model, vectorizer = load_model_and_vectorizer()
    X = vectorizer.transform(df_data['message'])
    y = df_data['label_num']
    y_pred = model.predict(X)
    from sklearn.metrics import accuracy_score
    model_accuracy = accuracy_score(y, y_pred)
else:
    st.stop()

# --- Colorful Title and Sidebar ---
st.markdown("<h1 style='text-align: center;'>📱 SMS Spam Detector</h1>", unsafe_allow_html=True)
st.markdown("<hr style='border: 2px solid #ff5858;'>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🌟 Model Performance")
    st.markdown(
        f"<div style='background: linear-gradient(90deg, #43c6ac 0%, #f8ffae 100%);"
        "border-radius:10px;padding:10px 20px;margin-bottom:10px;'>"
        f"<b>Random Forest Accuracy:</b> <span style='color:#ff5858;font-size:1.2em;'>{model_accuracy * 100:.2f}%</span>"
        "</div>",
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.markdown("### 🤖 Powered by Machine Learning")

# --- Spam Detector Only ---
st.markdown("#### Enter your SMS message below and click <span style='color:#ff5858;'>Classify Message</span> to check if it's <b>Spam</b> or <b>Ham</b>!", unsafe_allow_html=True)

user_input = st.text_area(
    "Type your SMS message here:",
    "WINNER! Claim your FREE prize now! Text PRIZE to 80808.",
    height=120
)

if st.button("Classify Message"):
    if user_input.strip():
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]
        probabilities = model.predict_proba(input_vector)[0]
        st.markdown("### 🎯 Prediction Result:")
        if prediction == 1:
            st.markdown(
                "<div style='background: linear-gradient(90deg, #ff5858 0%, #f09819 100%);"
                "border-radius:10px;padding:20px 10px;text-align:center;'>"
                "<span style='color:white;font-size:1.5em;font-weight:bold;'>🚨 SPAM MESSAGE 🚨</span>"
                "</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<div style='background: linear-gradient(90deg, #43c6ac 0%, #f8ffae 100%);"
                "border-radius:10px;padding:20px 10px;text-align:center;'>"
                "<span style='color:#222;font-size:1.5em;font-weight:bold;'>✅ HAM (Legitimate) MESSAGE ✅</span>"
                "</div>",
                unsafe_allow_html=True
            )
        st.markdown(
            f"<div style='margin-top:10px;'>"
            f"<b>Confidence (Ham/Spam):</b> "
            f"<span style='color:#43c6ac;font-weight:bold;'>{probabilities[0]:.2f}</span> / "
            f"<span style='color:#ff5858;font-weight:bold;'>{probabilities[1]:.2f}</span>"
            f"</div>",
            unsafe_allow_html=True
        )
    else:
        st.warning("Please enter a message to classify.")
