import streamlit as st
import requests

st.title("FitFinder AI")

resume_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"])
jd_file = st.file_uploader("Upload Job Description", type=["pdf", "docx", "txt"])

if st.button("Submit") and resume_file and jd_file:
    files = {
        "resume": (resume_file.name, resume_file.getvalue(), resume_file.type),
        "jd": (jd_file.name, jd_file.getvalue(), jd_file.type),
    }
    response = requests.post("http://localhost:8000/upload/", files=files)
    if response.status_code == 200:
        st.success("Files uploaded successfully!")
        st.json(response.json())
    else:
        st.error("Failed to upload files.") 