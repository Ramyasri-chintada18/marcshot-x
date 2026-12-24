# NeuroAssist AI — Dashboard User Guide

## 1. Doctor Dashboard (`/doctor/dashboard`)
- Accessible only to **verified doctors** with an approved hospital affiliation.
- Top bar includes the **hospital switcher** (verified against server-side affiliations).
- **Review tab (`ExaminationWorkspace`):**
  1. **MRI Classification:** model version, predicted class, 4-class scores, combined tumor score, abnormality flag, and Grad-CAM attention overlay disclaimer.
  2. **Groq Summary Generator (LLM 1):** `openai/gpt-oss-120b` preliminary summary, version, source (`REAL_LLM`), and **Regenerate** action.
  3. **Independent LLM Judge (LLM 2):** `openai/gpt-oss-20b` rubric scores (`/5` each, Python-computed total `/25`), factual errors, hallucination warnings, quality gate status, and **Re-evaluate** action.
  4. **Radiologist Review & Publication:** editable observations, reviewed findings, impression, recommendations, follow-up instructions, plus **Save Draft**, **Request AI Revision**, **Reject AI Summary**, **Approve Report**, and **Publish Report**.

## 2. Patient Dashboard (`/patient/dashboard`)
- **Reports:** tracks submitted examinations (`examination_status`), pending reviews, **`RE_REVIEW_REQUIRED`** warnings for legacy mock records, and final published doctor-approved reports with structured findings/impression/recommendations/follow-up and **Download Approved Report**.
- **Upload MRI / Report:** upload a single clean 2D MRI slice or past report document and optionally send it directly to a verified hospital.
- **Consent & Access:** grant or revoke time-limited cross-hospital access.
- **My Profile:** view unique `NA-PAT-XXXXXX` ID and update contact info.

## 3. Super Admin Dashboard (`/admin/dashboard`, login at `/admin/login`)
- **Overview:** aggregate counts, **AI Pipeline Service Status** (8 live checks), and **Aggregate Pipeline Statistics**.
- **Hospitals / Doctors / Users:** approve pending hospitals, verify doctor credentials/affiliations, activate/deactivate accounts.
- **Audit Logs:** immutable trail of signups, logins, inference runs, approvals, publications, consent changes, and mock-report flags.
