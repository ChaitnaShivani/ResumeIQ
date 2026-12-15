
import streamlit as st
import joblib

from pathlib import Path
from pypdf import PdfReader
from docx import Document


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ResumeIQ | Smart Resume Screening",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #f5f7fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #172554, #4f46e5, #7c3aed);
    padding: 38px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 8px;
}

.hero p {
    color: #e0e7ff;
    font-size: 17px;
}

.section-title {
    color: #172554;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.info-card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #e5e7eb;
    min-height: 115px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

.info-card h3 {
    color: #312e81;
    font-size: 19px;
}

.info-card p {
    color: #64748b;
    font-size: 14px;
}

.result-card {
    background: linear-gradient(120deg, #eef2ff, #f5f3ff);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #c7d2fe;
    margin-top: 20px;
}

.result-card h2 {
    color: #312e81;
    font-size: 28px;
}

.result-card p {
    color: #475569;
    font-size: 16px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 25px;
    font-size: 13px;
}

div.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 24px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    color: white;
    border: 1px solid #4f46e5;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

# Find the folder containing app.py
BASE_DIR = Path(__file__).resolve().parent

# Model must be in the same folder as app.py
MODEL_PATH = BASE_DIR / "resume_classifier.pkl"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Please upload resume_classifier.pkl to your GitHub repository."
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.info(
        "Check that resume_classifier.pkl is present "
        "in the same GitHub folder as app.py."
    )
    st.stop()


# ==========================================
# 4. TEXT EXTRACTION FUNCTIONS
# ==========================================

def extract_pdf(file):

    reader = PdfReader(file)
    text = []

    for page in reader.pages:
        text.append(page.extract_text() or "")

    return "\n".join(text)


def extract_docx(file):

    doc = Document(file)
    text = []

    # Extract paragraphs
    for paragraph in doc.paragraphs:
        text.append(paragraph.text)

    # Extract tables
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                text.append(cell.text)

    return "\n".join(text)


def extract_txt(file):

    return file.getvalue().decode(
        "utf-8",
        errors="ignore"
    )


def extract_resume_text(file):

    extension = Path(file.name).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file)

    elif extension == ".docx":
        return extract_docx(file)

    elif extension == ".txt":
        return extract_txt(file)

    else:
        raise ValueError("Unsupported file format")


# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📄 ResumeIQ")

    st.caption("AI-powered resume classification")

    st.divider()

    st.subheader("Supported Categories")

    categories = [
        "PeopleSoft Resume",
        "React Developer",
        "SQL Developer",
        "workday"
    ]

    for category in categories:
        st.markdown(f"✓ {category}")

    st.divider()

    st.info(
        "Upload a resume to identify its most likely "
        "professional category."
    )

    st.caption("Machine Learning | TF-IDF + SVM")


# ==========================================
# 6. MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>ResumeIQ</h1>

    <p>
    Intelligent Resume Classification System
    </p>

    <p>
    Simplify resume screening with Machine Learning.
    Upload a resume and discover its predicted category
    in seconds.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. CATEGORY CARDS
# ==========================================

st.markdown(
    '<div class="section-title">Classification Categories</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

category_data = [
    (col1, "⚛️", "React Developer", "Frontend development"),
    (col2, "🏢", "PeopleSoft", "Enterprise applications"),
    (col3, "🗄️", "SQL Developer", "Database development"),
    (col4, "☁️", "Workday", "HR cloud applications")
]

for col, emoji, name, description in category_data:

    with col:
        st.markdown(f"""
        <div class="info-card">
            <h3>{emoji} {name}</h3>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# 8. RESUME UPLOAD
# ==========================================

st.markdown(
    '<div class="section-title">Upload Your Resume</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a PDF, DOCX or TXT resume",
    type=["pdf", "docx", "txt"],
    help="Upload a resume in PDF, DOCX or TXT format."
)


if uploaded_file is not None:

    st.success(
        f"Uploaded successfully: {uploaded_file.name}"
    )

    file_size = len(uploaded_file.getvalue()) / 1024

    st.caption(
        f"File size: {file_size:.2f} KB"
    )

    if st.button("✨ Classify Resume"):

        try:

            with st.spinner("Analyzing resume..."):

                # Extract resume text
                resume_text = extract_resume_text(uploaded_file)

                if not resume_text.strip():

                    st.error(
                        "No readable text found. "
                        "The PDF may be scanned or image-based."
                    )

                    st.stop()

                # IMPORTANT:
                # Pass raw extracted text because the trained
                # TF-IDF + SVM pipeline was trained on raw text.
                prediction = model.predict([resume_text])[0]


            # ==========================================
            # 9. DISPLAY CLASSIFICATION RESULT
            # ==========================================

            st.markdown("""
            <div class="result-card">
                <p>ANALYSIS COMPLETE</p>
                <h2>🎯 Resume Classification Result</h2>
            </div>
            """, unsafe_allow_html=True)

            st.success(
                f"Predicted Category: {prediction}"
            )

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.metric(
                    "Predicted Category",
                    prediction
                )

            with result_col2:

                st.metric(
                    "Extracted Characters",
                    f"{len(resume_text):,}"
                )

            st.info(
                "This is a machine learning prediction for HR "
                "decision support. Please review the resume "
                "manually before making any recruitment decision."
            )

        except Exception as e:

            st.error(
                f"Error processing resume: {e}"
            )


# ==========================================
# 10. FOOTER
# ==========================================

st.markdown("""
<div class="footer">

    <hr>

    <b>ResumeIQ</b> | Intelligent Resume Classification System

    <br><br>

    Built using Python, TF-IDF, Support Vector Machine
    and Streamlit.

</div>
""", unsafe_allow_html=True)
