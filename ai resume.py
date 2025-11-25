"""
AI Resume Coach — Dark Mode Lightweight Edition
app.py

- Lightweight Flask app to accept PDF / JPG / PNG resume uploads.
- Extracts text from digital PDFs (pdfplumber) or scanned PDFs/images (pdf2image + pytesseract).
- Preprocess images with OpenCV to improve OCR.
- Extracts structured fields (name, email, phone, skills, education, experience) with regex/heuristics.
- Provides rule-based enhancement suggestions and 5 interview questions.
- Provides downloadable enhanced TXT summary.
- No heavy ML models — runs on CPU.

Before running:
- Install Tesseract OCR (https://github.com/UB-Mannheim/tesseract/wiki).
- Install Poppler for Windows if using scanned PDFs (https://github.com/oschwartz10612/poppler-windows/releases).
- Optionally set environment variables:
    TESSERACT_CMD -> full path to tesseract.exe (Windows)
    POPPLER_PATH -> path to poppler 'bin' folder (Windows)
"""


import os
import re
import io
import math
from typing import List, Tuple
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
from werkzeug.utils import secure_filename


# PDF and OCR libraries
import pdfplumber
from pdf2image import convert_from_path
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR"

from PIL import Image
import numpy as np
import cv2

# -----------------------
# Configuration
# -----------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
MAX_FILE_MB = 12
MAX_PDF_PAGES = 8  # to keep processing light for CPU

# Skills keyword list (customize)
SKILL_KEYWORDS = [
    "python", "java", "c++", "c#", "javascript", "sql", "excel",
    "machine learning", "data analysis", "nlp", "pandas", "numpy",
    "django", "flask", "react", "aws", "git", "linux", "azure",
    "communication", "leadership", "project management"
]

# Allow user to set paths via env (Windows)
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")  # e.g., "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
POPPLER_PATH = os.environ.get("POPPLER_PATH")  # e.g., "C:\\poppler\\Library\\bin"

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

app = Flask(__name__)
app.secret_key = "change_this_dev_only"  # change in production


# -----------------------
# Utilities
# -----------------------
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def file_size_ok(file_storage) -> bool:
    """
    Check uploaded FileStorage size is within MAX_FILE_MB.
    """
    file_storage.stream.seek(0, os.SEEK_END)
    size = file_storage.stream.tell()
    file_storage.stream.seek(0)
    return size <= MAX_FILE_MB * 1024 * 1024


# -----------------------
# Image preprocessing
# -----------------------
def preprocess_image_for_ocr(pil_image: Image.Image) -> Image.Image:
    """
    Perform preprocessing on a PIL image for better OCR accuracy:
      - convert to grayscale
      - resize (if large)
      - bilateral filter to reduce noise
      - adaptive threshold (B/W)
      - optional slight sharpening
    Returns a PIL Image ready for pytesseract.
    """
    # Convert PIL to OpenCV (numpy) BGR
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize if large
    h, w = gray.shape
    max_dim = 1400
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # Denoise a bit
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)

    # Adaptive threshold
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 15)

    # Optional deskew
    coords = np.column_stack(np.where(th > 0))
    if coords.size:
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) > 0.1:
            (h, w) = th.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            th = cv2.warpAffine(th, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Convert back to PIL
    final = Image.fromarray(th)
    return final


# -----------------------
# OCR helpers (pytesseract)
# -----------------------
def ocr_image(pil_image: Image.Image) -> Tuple[str, float]:
    """
    Run pytesseract.image_to_data to get text and confidence values.
    Returns (combined_text, avg_confidence between 0..1).
    """
    # Convert to RGB because pytesseract can expect it
    rgb = pil_image.convert("RGB")
    # data dict
    data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)
    texts = []
    confs = []
    n_boxes = len(data.get("text", []))
    for i in range(n_boxes):
        txt = data["text"][i].strip()
        conf = data["conf"][i]
        if txt:
            texts.append(txt)
            try:
                conf_val = float(conf)
            except:
                conf_val = 0.0
            # Tesseract returns -1 for some blocks; clamp
            if conf_val >= 0:
                confs.append(conf_val / 100.0)
    avg_conf = float(sum(confs) / len(confs)) if confs else 0.0
    combined = " ".join(texts)
    return combined, avg_conf


# -----------------------
# PDF extraction (digital or scanned)
# -----------------------
def extract_text_from_pdf(path: str, max_pages: int = MAX_PDF_PAGES) -> Tuple[str, float]:
    """
    Extract text from PDF:
    - First try pdfplumber to get digital text.
    - If no text found, use pdf2image to convert pages to images then OCR each page.
    Returns (combined_text, avg_confidence).
    """
    combined_text = ""
    confidences = []

    # Try pdfplumber (fast for digital PDFs)
    try:
        with pdfplumber.open(path) as pdf:
            pages = pdf.pages[:max_pages]
            for p in pages:
                t = p.extract_text()
                if t and t.strip():
                    combined_text += t.strip() + "\n"
    except Exception as e:
        # pdfplumber may fail on some PDFs; fallback to scanned flow
        print("pdfplumber error:", e)

    if combined_text.strip():
        # We consider pdfplumber extraction very confident
        return combined_text.strip(), 1.0

    # Scanned PDF path: convert pages to images and OCR
    try:
        if POPPLER_PATH:
            pil_pages = convert_from_path(path, dpi=300, poppler_path=POPPLER_PATH)
        else:
            pil_pages = convert_from_path(path, dpi=300)
        pil_pages = pil_pages[:max_pages]
        for page_image in pil_pages:
            pre = preprocess_image_for_ocr(page_image)
            txt, conf = ocr_image(pre)
            if txt:
                combined_text += txt + "\n"
                confidences.append(conf)
    except Exception as e:
        print("pdf2image / OCR error:", e)
        # Give a fallback: try direct OCR on PDF (rarely works)
        try:
            page_img = Image.open(path)
            pre = preprocess_image_for_ocr(page_img)
            txt, conf = ocr_image(pre)
            combined_text += txt
            confidences.append(conf)
        except Exception:
            pass

    avg_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
    return combined_text.strip(), avg_conf


def extract_text_from_image_file(path: str) -> Tuple[str, float]:
    """Load image file, preprocess, OCR, and return text and confidence."""
    try:
        pil = Image.open(path).convert("RGB")
    except Exception as e:
        # fallback read via OpenCV to support unicode paths on Windows
        arr = np.fromfile(path, dtype=np.uint8)
        pil = Image.fromarray(cv2.imdecode(arr, cv2.IMREAD_COLOR))
    pre = preprocess_image_for_ocr(pil)
    txt, conf = ocr_image(pre)
    return txt.strip(), conf


# -----------------------
# Text cleaning & extraction heuristics
# -----------------------
def clean_text(raw: str) -> str:
    """Normalize whitespace and remove repeated empty lines."""
    t = raw.replace("\r\n", "\n")
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def find_emails(text: str) -> List[str]:
    return re.findall(r"[\w\.-]+@[\w\.-]+\.\w+", text)


def find_phones(text: str) -> List[str]:
    # Basic phone pattern: sequences of digits and common separators, min length 7 digits
    matches = re.findall(r"(\+?\d[\d\-\s().]{6,}\d)", text)
    cleaned = [re.sub(r"[^\d+]", "", m) for m in matches]
    # filter short
    cleaned = [c for c in cleaned if len(re.sub(r"\D", "", c)) >= 7]
    return cleaned


def guess_name(text: str) -> str:
    """
    Heuristic: first non-empty line with 2-4 words and not containing email/phone.
    """
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if "@" in s or re.search(r"\d", s):
            continue
        words = s.split()
        if 1 < len(words) <= 4 and sum(1 for w in words if w[0].isupper()) >= 1:
            return s
    return "Name not detected"


def find_education(text: str) -> List[str]:
    keys = ["university", "college", "bachelor", "master", "bs", "ba", "msc", "mba", "phd", "degree"]
    found = []
    for line in text.splitlines():
        l = line.lower()
        if any(k in l for k in keys):
            found.append(line.strip())
    return found or ["No clear education found"]


def find_experience(text: str) -> List[str]:
    # Heuristic: find lines with year ranges or 'experience' heading
    ex = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if re.search(r"\bexperience\b", line, flags=re.I):
            # take few next lines
            ex.extend([ln.strip() for ln in lines[i + 1: i + 6] if ln.strip()])
    # year ranges
    ex.extend([ln.strip() for ln in lines if re.search(r"(19|20)\d{2}", ln)])
    ex = list(dict.fromkeys(ex))
    return ex or ["No clear experience found"]


def find_skills(text: str, keywords=SKILL_KEYWORDS) -> List[str]:
    found = set()
    low = text.lower()
    for k in keywords:
        if k.lower() in low:
            found.add(k)
    return sorted(found)


# -----------------------
# Enhancement & interview suggestions
# -----------------------
def detect_passive(sentence: str) -> bool:
    # Simple passive heuristic: 'was/ were / is / are' + past participle (word ending with -ed)
    if re.search(r"\b(was|were|is|are|been|being)\b\s+\b\w+ed\b", sentence, flags=re.I):
        return True
    return False


def suggest_bullets(experience_list: List[str]) -> List[str]:
    """Simple rewrite helper: suggest making bullets measurable."""
    suggestions = []
    for ex in experience_list[:5]:
        s = ex.strip()
        if len(s) < 40:
            suggestions.append(f"Rewrite suggestion: start with action + metric. e.g., 'Improved X by Y% by doing Z' instead of '{s}'")
        else:
            suggestions.append(f"Polish: try adding a measurable result to '{s}'")
    return suggestions


def generate_interview_questions(skills: List[str], experience: List[str]) -> List[str]:
    qs = []
    low_skills = [s.lower() for s in skills]
    if "python" in low_skills:
        qs.append("Describe a Python project you built and a technical challenge you solved.")
    if "machine learning" in low_skills or "nlp" in low_skills:
        qs.append("Which ML method did you use in a past project and why?")
    if experience and experience != ["No clear experience found"]:
        qs.append("Tell me about a project where you had to manage tight deadlines.")
    # fill until 5
    fillers = [
        "How do you handle working in a team with different opinions?",
        "How do you keep your technical skills current?",
        "Describe a time you faced a failure and what you learned."
    ]
    i = 0
    while len(qs) < 5 and i < len(fillers):
        qs.append(fillers[i]); i += 1
    return qs[:5]


def build_suggestions(text: str, skills: List[str], experience: List[str]) -> List[str]:
    suggestions = []
    if not skills:
        suggestions.append("Add a 'Skills' section with relevant keywords (6-10 items).")
    else:
        suggestions.append("Detected skills: " + ", ".join(skills))
    # Passive voice check
    sentences = re.split(r"[.\n]", text)
    passive = [s.strip() for s in sentences if detect_passive(s)]
    if passive:
        suggestions.append("Some bullet points look passive. Use active voice (e.g., 'Led the team' instead of 'Was responsible for leading').")
        suggestions.append("Example rewrite: " + (passive[0][:120] + "..."))
    suggestions.extend(suggest_bullets(experience))
    return suggestions


# -----------------------
# Routes
# -----------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        flash("No file part", "error")
        return redirect(url_for("index"))

    f = request.files["file"]
    if f.filename == "":
        flash("No selected file", "error")
        return redirect(url_for("index"))

    if not allowed_file(f.filename):
        flash("Unsupported file type. Use PDF, PNG, JPG or JPEG.", "error")
        return redirect(url_for("index"))

    if not file_size_ok(f):
        flash(f"File too large. Max {MAX_FILE_MB} MB.", "error")
        return redirect(url_for("index"))

    filename = secure_filename(f.filename)
    saved_path = os.path.join(UPLOAD_FOLDER, filename)
    f.save(saved_path)

    # Extract text depending on extension
    
    ext = filename.rsplit(".", 1)[1].lower()
    extracted = ""
    confidence = 0.0
    try:
        if ext == "pdf":
            extracted, confidence = extract_text_from_pdf(saved_path)
        else:
            extracted, confidence = extract_text_from_image_file(saved_path)
    except Exception as e:
        flash(f"Error processing file: {e}", "error")
        return redirect(url_for("index"))

    cleaned = clean_text(extracted)
    if not cleaned:
        flash("No text could be extracted — try a clearer scan or a different file.", "error")
        return redirect(url_for("index"))

    name = guess_name(cleaned)
    emails = find_emails(cleaned)
    phones = find_phones(cleaned)
    education = find_education(cleaned)
    experience = find_experience(cleaned)
    skills = find_skills(cleaned)
    suggestions = build_suggestions(cleaned, skills, experience)
    questions = generate_interview_questions(skills, experience)

    # Highlight skills in text
    highlighted = cleaned
    for s in sorted(skills, key=len, reverse=True):
        try:
            highlighted = re.sub(rf"(?i)\b({re.escape(s)})\b", r"<mark>\1</mark>", highlighted)
        except re.error:
            pass

    ocr_warning = None
    if confidence and confidence < 0.45:
        ocr_warning = "OCR confidence is low for this file. Results may be noisy."

    return render_template(
        "result.html",
        filename=filename,
        raw_text=cleaned,
        highlighted_text=highlighted,
        name=name,
        emails=emails,
        phones=phones,
        education=education,
        experience=experience,
        skills=skills,
        suggestions=suggestions,
        questions=questions,
        ocr_warning=ocr_warning,
        confidence=round(confidence, 2)
    )


@app.route("/download_txt/<filename>")
def download_txt(filename):
    """Create a plain text file containing extracted & enhanced resume and return it."""
    path = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(path):
        return "File not found", 404
    # Re-extract to ensure consistency (quick)
    ext = filename.rsplit(".", 1)[1].lower()
    if ext == "pdf":
        text, _ = extract_text_from_pdf(path)
    else:
        text, _ = extract_text_from_image_file(path)
    cleaned = clean_text(text)
    skills = find_skills(cleaned)
    experience = find_experience(cleaned)
    suggestions = build_suggestions(cleaned, skills, experience)

    content = "=== Extracted Text ===\n\n" + cleaned + "\n\n=== Suggestions ===\n\n" + "\n".join(suggestions)
    mem = io.BytesIO()
    mem.write(content.encode("utf-8"))
    mem.seek(0)
    return send_file(mem, as_attachment=True, download_name=f"enhanced_{filename}.txt", mimetype="text/plain")


# -----------------------
# Run app
# -----------------------
if __name__ == "__main__":
    print("AI Resume Coach (Dark) starting — visit http://127.0.0.1:5000")
    app.run(debug=True)
