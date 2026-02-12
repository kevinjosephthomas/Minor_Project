import streamlit as st
import joblib
import pandas as pd
import re
import numpy as np
import requests
import whois
import os
from datetime import datetime
from scipy.sparse import hstack, csr_matrix
from PyPDF2 import PdfReader
import docx
from openai import OpenAI

# ================== LOAD ML MODELS ==================
model = joblib.load("fake_job_xgb_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
meta_columns = joblib.load("meta_columns.pkl")

# ================== GROQ CLIENT (SECURE) ==================
try:
    api_key = st.secrets["API_KEY"]
except (KeyError, FileNotFoundError):
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("❌ API_KEY not found. Please set it in Streamlit secrets or environment variables.")
        st.stop()

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

st.set_page_config(page_title="Offer Letter Fraud Detector", layout="wide")
st.title("🛡️ Offer Letter Legitimacy & Job Fraud Detector")

uploaded_file = st.file_uploader("📄 Upload Offer Letter", type=["pdf", "docx", "txt"])

# ================== FILE TEXT EXTRACTION ==================
def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        return " ".join([page.extract_text() or "" for page in reader.pages])
    elif file.name.endswith(".docx"):
        doc = docx.Document(file)
        return "\n".join([p.text for p in doc.paragraphs])
    else:
        return file.read().decode("utf-8")

# ================== LLM INFO EXTRACTION (TRUNCATED) ==================
MAX_CHARS = 4000  # Prevent token overflow

def extract_offer_details(text):
    short_text = text[:MAX_CHARS]

    prompt = f"""
    Extract:
    - Company Name
    - Job Title
    - Location
    - Salary
    - Contact Email

    Offer Letter:
    {short_text}
    """

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

# ================== DOMAIN CHECKS ==================
def extract_domain(email):
    match = re.search(r'@([\w.-]+)', email)
    return match.group(1) if match else None

def check_website(domain):
    try:
        r = requests.get(f"https://{domain}", timeout=5)
        return r.status_code == 200
    except:
        return False

def domain_age_days(domain):
    try:
        info = whois.whois(domain)
        creation = info.creation_date
        if isinstance(creation, list):
            creation = creation[0]
        return (datetime.now() - creation).days
    except:
        return None

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

# ================== MAIN PROCESS ==================
if uploaded_file and st.button("🔍 Analyze Offer Letter"):

    raw_text = extract_text(uploaded_file)

    st.subheader("📄 Extracted Text Preview")
    st.write(raw_text[:1200])

    # -------- LLM Extraction --------
    details = extract_offer_details(raw_text)
    st.subheader("🤖 Extracted Offer Details (Groq LLM)")
    st.write(details)

    # -------- Email & Domain --------
    email_match = re.search(r'[\w\.-]+@[\w\.-]+', raw_text)
    email = email_match.group(0) if email_match else ""
    domain = extract_domain(email)

    website_exists = check_website(domain) if domain else False
    age_days = domain_age_days(domain) if domain else None

    # -------- ML Fraud Prediction --------
    clean = clean_text(raw_text)
    X_text = tfidf.transform([clean])

    dummy_meta = pd.DataFrame([np.zeros(len(meta_columns))], columns=meta_columns)
    df_meta_sparse = csr_matrix(dummy_meta.astype(np.float64).values)

    X = hstack([X_text, df_meta_sparse])
    base_prob = model.predict_proba(X)[0][1] * 100

    # -------- Risk Adjustments --------
    risk_score = base_prob

    if not website_exists:
        risk_score += 20
    if age_days and age_days < 180:
        risk_score += 25
    if any(x in email.lower() for x in ["gmail.com", "yahoo.com", "outlook.com"]):
        risk_score += 15

    risk_score = min(risk_score, 100)

    # -------- LLM Explanation --------
    explanation_prompt = f"""
    Offer letter domain: {domain}
    Website exists: {website_exists}
    Domain age: {age_days} days
    Email: {email}
    Fraud risk score: {risk_score}

    Explain simply if this offer letter looks legitimate or suspicious.
    """

    explanation = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": explanation_prompt}]
    ).choices[0].message.content

    # -------- FINAL OUTPUT --------
    st.subheader("📊 Final Decision")

    if risk_score > 70:
        st.error(f"⚠️ Likely FAKE Offer Letter ({risk_score:.2f}% risk)")
    elif risk_score > 40:
        st.warning(f"⚠️ Suspicious Offer Letter ({risk_score:.2f}% risk)")
    else:
        st.success(f"✅ Likely Legitimate Offer Letter ({100-risk_score:.2f}% confidence)")

    st.subheader("🧠 AI Explanation")
    st.write(explanation)
