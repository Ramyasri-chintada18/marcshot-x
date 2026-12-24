# NeuroAssist AI – Intelligent Brain MRI Review Assistant

> **Research Prototype Notice:** NeuroAssist AI is a hackathon/research prototype for assisted brain MRI review — **not** a clinically validated diagnostic device. All AI outputs require verification by a qualified radiologist.

---

## 1. Problem Statement

Radiologists frequently review large volumes of brain MRI images under heavy workloads:
- Manual review of numerous MRI slices is time-consuming and prone to fatigue.
- Subtle abnormalities can be overlooked without prioritization.
- Preparing structured preliminary findings and patient reports adds administrative overhead.
- Unchecked AI-generated medical summaries risk hallucinations, unsupported claims, or invented findings.

**Goal:** Build a reliable, multi-hospital AI-powered brain MRI review assistant that flags potentially abnormal images, provides visual explanations, generates cautious grounded preliminary summaries, independently evaluates those summaries for factual consistency, and keeps a verified radiologist in full control of final approval and publication.

---

## 2. Solution Approach

NeuroAssist AI implements an end-to-end **human-in-the-loop** pipeline rather than an automated diagnostic system:

```text
MRI Upload (Validated Grayscale Slice)
   → Deterministic Preprocessing (224×224, RGB, ImageNet Normalization)
   → Deep Learning Model (BaselineCNN / ResNet18, trained from scratch)
   → 4-Class Softmax Scores + Combined Tumor Score + Abnormality Flag
   → Explainable AI (Grad-CAM model attention overlay)
   → LLM 1: Groq Summary Generator (openai/gpt-oss-120b, anonymized JSON only)
   → LLM 2: Independent LLM Judge (openai/gpt-oss-20b, 5-criterion /25 rubric)
   → Deterministic Python Factual & Hallucination Checks (max 2 auto-revisions)
   → Verified Radiologist Review, Edit, Approve & Publish
   → Patient Portal (approved report & download)
```

### Key Features
- **Multi-Hospital Role-Based Access:** Separate dashboards for **Doctor**, **Patient**, and **Super Admin** (`/admin/login`), protected by Argon2id hashing, short-lived JWTs, rotating HttpOnly refresh cookies, and CSRF protection.
- **MRI Upload Guard:** Rejects corrupted, tiny, colorful/heatmap-overlay, bright-document/screenshot, and QR/binary uploads before inference.
- **Shared Doctor Queue & First-Acceptance Completion:** Unassigned patient reports appear in every verified doctor's queue; once any verified doctor accepts/approves, the report is marked completed for the patient.
- **Responsible AI & Clinical Safety:**
  - Trained strictly on the organizer-provided dataset (`pretrained=False`, no external datasets).
  - Never sends raw MRI images or patient PII to external LLM APIs.
  - Strictly separates Summary Generator (`openai/gpt-oss-120b`) and Independent Judge (`openai/gpt-oss-20b`).
  - Automatic mock fallback is disabled when `MOCK_MODE=false` (explicit `MODEL_UNAVAILABLE` error instead of simulated outputs).
  - Legacy mock records remain labeled `RE_REVIEW_REQUIRED` and cannot be downloaded as verified reports.

---

## 3. Tech Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React.js, Vite, Tailwind CSS, React Router DOM, Axios, Lucide React, Recharts |
| **Backend** | Python (`3.11` / `3.13`), FastAPI, Uvicorn, Pydantic v2 |
| **Database** | SQLAlchemy ORM, SQLite (`neuroassist.db`) |
| **Auth & Security** | Argon2id (`pwdlib`), JWT (`PyJWT`), HttpOnly refresh cookies, CSRF (`X-CSRF-Token`), RBAC, audit logs |
| **Deep Learning & XAI** | PyTorch, Torchvision, Custom `BaselineCNN`, `BrainMRIResNet18` (`pretrained=False`), Grad-CAM |
| **Image & Evaluation** | Pillow, NumPy, OpenCV *(mock fallback only)*, Scikit-learn, Matplotlib |
| **Generative AI** | Groq API (`groq`), `openai/gpt-oss-120b` (Generator), `openai/gpt-oss-20b` (Independent Judge) |
| **Testing & Tooling** | Pytest, Git / GitHub, `python-dotenv` |

---

## 4. Quick Setup & Running Locally

### Prerequisites
- Python `3.11+` (or Conda environment with `torch`, `torchvision`, `groq`, `fastapi`, `uvicorn`, `sqlalchemy`, `pwdlib`, `email-validator`)
- Node.js `18+` & npm

### 1. Environment Configuration
Copy `.env.example` to `backend/.env` and configure your local secrets (never commit `.env`):
```env
LLM_PROVIDER=groq
GROQ_API_KEY=<your_groq_api_key>
LLM_GENERATOR_MODEL=openai/gpt-oss-120b
LLM_JUDGE_MODEL=openai/gpt-oss-20b
MODEL_WEIGHTS_PATH=ml_model/weights/brain_mri_model.pth
MOCK_MODE=false
JWT_SECRET_KEY=<random_secret>
ADMIN_EMAIL=admin@neuroassist.ai
ADMIN_PASSWORD=<strong_password>
```

### 2. Start Backend (FastAPI)
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
- API Docs: http://127.0.0.1:8000/docs
- Health Check: http://127.0.0.1:8000/api/v1/health

### 3. Start Frontend (React + Vite)
```powershell
npm install --prefix frontend
npm run dev --prefix frontend
```
- App: http://localhost:5173
- Login: `/login` · Signup: `/signup` · Super Admin Login: `/admin/login`

### 4. Run Automated Tests
```powershell
python -m pytest backend\tests -v
```

---

## 5. Limitations
- The organizer-provided dataset contains individual 2D MRI images without patient identifiers; **patient-level independence cannot be established**.
- The classifier covers 4 categories only (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`) and produces uncalibrated softmax scores.
- Grad-CAM highlights model attention only and is **not** a confirmed tumor boundary or segmentation.
- LLM-as-Judge scores are automated quality checks, **not** clinical validation.
