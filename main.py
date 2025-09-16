from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss
import pdfplumber
import docx
import os
import re
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
import json

genai.configure(api_key=os.environ.get("GEMINI_API_KEY", ""))

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

SECTION_CANONICAL_MAP = {
    r'(skill[s]?|technical skills?|skill set)': 'skills',
    r'(experience|work experience|professional experience|employment history)': 'experience',
    r'(education|academic background)': 'education',
    r'(certification[s]?)': 'certifications',
    r'(project[s]?)': 'projects',
    r'(summary|profile|objective)': 'summary',
    r'(achievements?|awards?)': 'achievements',
    r'(responsibilities|job responsibilities)': 'responsibilities',
    r'(eligibility|criteria|requirements)': 'eligibility',
    r'(gaps)': 'gaps'
}
PRIORITY_SECTIONS = [
    "skills", "experience", "responsibilities", "education",
    "certifications", "projects", "achievements",
    "summary", "eligibility", "gaps"
]

def canonicalize_section(header: str):
    for pattern, canon in SECTION_CANONICAL_MAP.items():
        if re.fullmatch(pattern, header.strip().lower()):
            return canon
    return header.strip().lower()

def extract_text_from_file(upload_file):
    if upload_file.filename.endswith('.txt'):
        return upload_file.file.read().decode('utf-8')
    elif upload_file.filename.endswith('.pdf'):
        text = ""
        with pdfplumber.open(upload_file.file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    elif upload_file.filename.endswith('.docx'):
        doc = docx.Document(upload_file.file)
        return "\n".join([para.text for para in doc.paragraphs])
    else:
        return ""

def call_gemini(prompt: str) -> str:
    try:
        model_llm = genai.GenerativeModel('models/gemini-2.5-pro')
        response = model_llm.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"Gemini API error: {e}")
        return ""

def split_into_sections(text: str) -> dict:
    header_regex = r"^([A-Za-z \-]+):?\s*$"
    matches = list(re.finditer(header_regex, text, re.MULTILINE))
    sections = {}
    if not matches:
        sections['full_text'] = text
        return sections
    for i, match in enumerate(matches):
        section_name = canonicalize_section(match.group(1))
        start = match.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_name in sections:
            sections[section_name] += "\n" + section_text
        else:
            sections[section_name] = section_text
    return sections

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

def get_embedding(text):
    return model.encode(text).tolist()

def build_faiss_index(embeddings):
    dim = len(embeddings[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index

def cosine_similarity(vec1, vec2):
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))

def extract_skills_from_text(text: str) -> list:
    if not text.strip():
        return []
    prompt = (
        "Extract and list all professional and technical skills mentioned in the following text as a comma-separated list:\n"
        f"{text}\n"
    )
    skills_text = call_gemini(prompt)
    return [s.strip().lower() for s in skills_text.split(",") if s.strip()]

def compare_skills(jd_skills, resume_skills):
    jd_skills_set = set(jd_skills)
    resume_skills_set = set(resume_skills)
    matched_skills = jd_skills_set.intersection(resume_skills_set)
    missing_skills = jd_skills_set.difference(resume_skills_set)
    matched_percent = round(len(matched_skills) / len(jd_skills) * 100, 2) if jd_skills else 0
    return {
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "matched_percent": matched_percent,
    }

def get_fit_adjective(score: float) -> str:
    if score >= 85:
        return "excellent"
    elif score >= 70:
        return "good"
    elif score >= 50:
        return "moderate"
    elif score >= 30:
        return "fair"
    else:
        return "poor"

def generate_compatibility_score(resume_text: str, jd_text: str) -> float:
    prompt = (
        "You are an expert in HR matching. Given this job description and candidate resume, "
        "rate the compatibility as a percentage from 0 to 100, with an explanation.\n\n"
        "Job Description:\n"
        f"{jd_text}\n\n"
        "Resume:\n"
        f"{resume_text}\n\n"
        "Respond ONLY with a number from 0 to 100 indicating the compatibility score."
    )
    response = call_gemini(prompt)
    try:
        score = float(re.findall(r"\d+", response)[0])
        if 0 <= score <= 100:
            return round(score, 2)
    except:
        pass
    return 0.0

def generate_llm_section_feedback(resume_text: str, jd_text: str, section_name: str) -> str:
    prompt = (
        f"You are an expert HR assistant.\n\n"
        f"Given the job description section ({section_name}):\n{jd_text}\n\n"
        f"And the candidate's corresponding resume section:\n{resume_text}\n\n"
        f"Provide a concise analysis of strengths and weaknesses of the candidate relative to this section."
    )
    return call_gemini(prompt)

def detect_critical_issues(resume_text: str, jd_text: str) -> str:
    prompt = (
        "Analyze the candidate resume and job description for critical eligibility issues, "
        "such as missing required qualifications, significant unexplained work or education gaps, "
        "or other blockers that may prevent candidate acceptance.\n\n"
        f"Resume:\n{resume_text}\n\nJD:\n{jd_text}\n\n"
        "List critical issues found, or state 'No critical issues found.'"
    )
    return call_gemini(prompt)

def suggest_improvements(jd_text: str) -> str:
    prompt = (
        "Suggest specific courses, certifications, or skill improvements a candidate should pursue "
        "to better match this job description and improve their chances of acceptance.\n\n"
        f"Job Description:\n{jd_text}\n\n"
        "List actionable suggestions."
    )
    return call_gemini(prompt)

def rank_alternate_roles(resume_text: str) -> list:
    prompt = (
        "Based on this candidate resume, list up to 5 alternative job roles or positions they may be a better fit for, "
        "other than the job description provided.\n\n"
        f"Resume:\n{resume_text}\n\n"
        "List the roles ranked from most suitable to least."
    )
    response = call_gemini(prompt)
    roles = [line.strip("- *1234567890. ") for line in response.split("\n") if line.strip()]
    return roles[:5]

def generate_overall_feedback(resume_text: str, jd_text: str) -> str:
    prompt = (
        "You are an expert HR assistant.\n\n"
        "Given this complete job description:\n"
        f"{jd_text}\n\n"
        "And this complete candidate resume:\n"
        f"{resume_text}\n\n"
        "Please provide a overall short summary of how well the candidate fits the job, "
        "and suggest specific improvements or advice to make changes in resume to increase the fit."
    )
    return call_gemini(prompt)

def aggregate_chunk_similarity(semantic_matches):
    total_score = 0.0
    count = 0
    for section, matches in semantic_matches.items():
        for match in matches:
            total_score += match.get("similarity_score", 0)
            count += 1
    if count == 0:
        return 0.0
    return round((total_score / count) * 100, 2)  # scale similarity (0-1) to percentage

@app.post("/upload/")
async def upload_file(resume: UploadFile = File(...), jd: UploadFile = File(...)):
    resume_text = extract_text_from_file(resume)
    jd_text = extract_text_from_file(jd)

    # Use regex-based section extraction only
    resume_sections = split_into_sections(resume_text)
    jd_sections = split_into_sections(jd_text)

    matched_sections = [s for s in PRIORITY_SECTIONS if s in resume_sections and s in jd_sections]
    if not matched_sections:
        matched_sections = ["full_text"]
        resume_sections["full_text"] = resume_text
        jd_sections["full_text"] = jd_text

    semantic_matches = {}
    skill_feedback = {}

    for section in matched_sections:
        jd_content = jd_sections[section]
        resume_content = resume_sections[section]

        jd_chunks = chunk_text(jd_content)
        resume_chunks = chunk_text(resume_content)

        jd_embs = [get_embedding(chunk) for chunk in jd_chunks]
        resume_embs = [get_embedding(chunk) for chunk in resume_chunks]

        if not resume_embs:
            continue
        index = build_faiss_index(resume_embs)

        chunk_matches = []
        for i, jd_emb in enumerate(jd_embs):
            D, I = index.search(np.array([jd_emb]), 1)
            match_idx = I[0][0]
            score = cosine_similarity(jd_emb, resume_embs[match_idx])
            chunk_matches.append({
                "jd_chunk": jd_chunks[i][:200],
                "matched_resume_chunk": resume_chunks[match_idx][:200],
                "similarity_score": round(score, 4)
            })
        semantic_matches[section] = chunk_matches

        if section == "skills":
            jd_skills = extract_skills_from_text(jd_content)
            resume_skills = extract_skills_from_text(resume_content)
            skill_feedback[section] = compare_skills(jd_skills, resume_skills)

    # Existing LLM-based compatibility score
    compatibility_score = generate_compatibility_score(resume_text, jd_text)

    # Aggregate numeric chunk similarity score
    chunk_similarity_score = aggregate_chunk_similarity(semantic_matches)

    # Combine LLM score (70%) and chunk-based score (30%)
    combined_score = round(0.7*compatibility_score + 0.3*chunk_similarity_score, 2)

    fit_adjective = get_fit_adjective(combined_score)

    strengths_weaknesses = {}
    for sec in matched_sections:
        strengths_weaknesses[sec] = generate_llm_section_feedback(resume_sections[sec], jd_sections[sec], sec)

    critical_issues = detect_critical_issues(resume_text, jd_text)
    suggestions = suggest_improvements(jd_text)
    alternate_roles = rank_alternate_roles(resume_text)
    overall_feedback = generate_overall_feedback(resume_text, jd_text)

    return {
        "resume_filename": resume.filename,
        "jd_filename": jd.filename,
        "compatibility_score": combined_score,
        "fit_adjective": fit_adjective,
        "strengths_weaknesses": strengths_weaknesses,
        "critical_issues": critical_issues,
        "suggestions": suggestions,
        "alternate_roles": alternate_roles,
        ##"skill_based_feedback": skill_feedback,
        ##"semantic_chunk_matches": semantic_matches,
        "overall_feedback": overall_feedback
    }
