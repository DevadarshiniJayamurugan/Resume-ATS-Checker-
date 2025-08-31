import streamlit as st
import pdfplumber
import docx
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import tempfile
import os

st.set_page_config(page_title="GenAI Resume Analyzer + Rewriter", layout="wide")

st.title("📄 GenAI Resume Analyzer + Rewriter (with HR Scoring)")

# Load models
@st.cache_resource
def load_models():
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return summarizer, model

summarizer, sim_model = load_models()

# Function to extract text from PDF or DOCX
def extract_text(uploaded_file):
    ext = uploaded_file.name.split(".")[-1].lower()
    if ext == "pdf":
        with pdfplumber.open(uploaded_file) as pdf:
            return "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
    elif ext == "docx":
        doc = docx.Document(uploaded_file)
        return "\n".join([para.text for para in doc.paragraphs])
    else:
        return "Unsupported format. Upload PDF or DOCX."

# UI Inputs
col1, col2 = st.columns(2)
with col1:
    resume_file = st.file_uploader("📤 Upload your Resume (PDF/DOCX)", type=["pdf", "docx"])
with col2:
    job_description = st.text_area("💼 Paste Job Description", height=200)

# Process
if resume_file and job_description:
    with st.spinner("🔍 Analyzing Resume..."):
        resume_text = extract_text(resume_file)

        # Semantic similarity scoring
        jd_embedding = sim_model.encode(job_description, convert_to_tensor=True)
        resume_embedding = sim_model.encode(resume_text, convert_to_tensor=True)
        similarity_score = util.pytorch_cos_sim(jd_embedding, resume_embedding).item()
        hr_score = round(similarity_score * 10, 2)  # scale to 10

        # Rewrite resume (summarized version)
        rewritten = summarizer(resume_text[:1024], max_length=250, min_length=100, do_sample=False)[0]['summary_text']

    # Display results
    st.subheader("📊 HR Fit Score")
    st.metric(label="Score out of 10", value=f"{hr_score}/10")

    st.subheader("🧠 Resume Feedback")
    if hr_score < 6:
        st.warning("Your resume is not very tailored to the job description. Consider adding role-relevant skills and phrases.")
    elif hr_score < 8:
        st.info("Your resume is fairly aligned. Add more specific keywords from the job description.")
    else:
        st.success("Your resume is highly aligned! Great job.")

    st.subheader("✍️ Suggested Rewrite (Summary Style)")
    st.text_area("Improved Version", rewritten, height=250)

    # Export
    st.download_button("⬇️ Download Rewritten Resume Summary as .txt", data=rewritten, file_name="rewritten_summary.txt")

elif resume_file:
    st.info("Paste a job description to begin analysis.")
elif job_description:
    st.info("Upload a resume file to begin analysis.")
else:
    st.info("Please upload your resume and provide a job description to begin.")
