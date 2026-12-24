# NeuroAssist AI — Complete User Workflow

> **Research Prototype Notice:** NeuroAssist AI is an educational/hackathon research prototype, **not** a clinically validated diagnostic device. All outputs require verification by a qualified radiologist.

## End-to-End Multi-Hospital Workflow

1. **Patient Signup & Login (`/signup`, `/login`)**
   - Register as **Patient** → receives a unique patient ID (`NA-PAT-XXXXXX`).
   - Log in with **email or phone number** + password.
2. **MRI Upload (Patient Dashboard)**
   - Upload a clean, individual 2D brain MRI image (PNG/JPG/JPEG/WEBP) or past medical report (PDF/TXT/image).
   - Select a verified hospital to request radiologist review.
   - Raw AI predictions, confidence scores, unapproved summaries, and Grad-CAM heatmaps are **never exposed** to patients.
3. **Doctor Signup, Verification & Login (`/signup`, `/login`, `/admin/login`)**
   - Doctors register with license credentials → start in `pending` status.
   - Super Admin logs in via **`/admin/login`** (not on the public login dropdown), verifies the doctor and hospital affiliation.
   - Verified doctors log in with **email + password** and switch between authorized hospitals.
4. **Real AI Pipeline (Doctor Dashboard — `ExaminationWorkspace`)**
   - **Preprocessing:** Resize to `224×224`, 3-channel RGB, ImageNet normalization.
   - **Inference:** Selected trained PyTorch model (`baseline_cnn` or `resnet18` from `ml_model/weights/brain_mri_model.pth`) outputs 4-class softmax scores (`glioma`, `meningioma`, `notumor`, `pituitary`), combined tumor score, and abnormality flag using the validation-selected threshold (`REAL_MODEL`).
   - **Explainability:** Real **Grad-CAM** attention overlay (model attention only, not verified tumor segmentation).
   - **LLM 1 — Summary Generator (`openai/gpt-oss-120b` via Groq):** Anonymized structured prediction JSON → cautious preliminary summary (never sends raw MRI images or patient PII).
   - **LLM 2 — Independent LLM Judge (`openai/gpt-oss-20b` via Groq):** Separate API call scoring Accuracy, Completeness, No Invented Findings, Clarity, and Cautious Wording (0–5 each; total `/25` recomputed in Python).
   - **Factual & Hallucination Checks:** Deterministic Python verification overriding numeric scores if unsupported findings/errors occur; max 2 automatic revisions.
5. **Radiologist Review & Publication**
   - Doctor reviews MRI, class scores, Grad-CAM, Groq summary, judge scores, and factual warnings.
   - Actions: **Save Draft**, **Request AI Revision**, **Reject AI Summary**, **Approve Report**, **Publish Report** (creates an immutable versioned `published_reports` record separate from raw AI drafts).
6. **Patient Report Viewing & Download**
   - Patient sees `Report available` with hospital name, radiologist name, exam date, approval date, reviewed findings, impression, recommendations, follow-up instructions, and can download the approved report.
   - Historical mock-mode records (`ANL_PAT_1_D593AA`, `ANL_PAT_2_81ABB2`) remain flagged **`RE_REVIEW_REQUIRED`** and return HTTP `403` on download.
