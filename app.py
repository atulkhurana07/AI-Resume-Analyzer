import streamlit as st
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Analyzer & Job Match System")

uploaded_resume = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
job_description = st.text_area("Paste Job Description")

def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

if uploaded_resume and job_description:

    resume_text = extract_text_from_pdf(uploaded_resume)

    documents = [resume_text, job_description]

    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(documents)

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
    score = similarity[0][0] * 100

    st.subheader(f"Job Match Score: {score:.2f}%")

    skills = ["python","machine learning","sql","data analysis","deep learning","statistics","pandas","numpy"]

    missing_skills = []

    for skill in skills:
        if skill not in resume_text.lower():
            missing_skills.append(skill)

    st.subheader("Missing Skills")

    for skill in missing_skills:
        st.write(skill)