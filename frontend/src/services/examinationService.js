import api from "./api";

const BASE = "/v1/examinations";

export const getExaminationDetail = (examId) =>
  api.get(`${BASE}/${encodeURIComponent(examId)}`).then((r) => r.data);

export const runExaminationAnalysis = (examId) =>
  api.post(`${BASE}/${encodeURIComponent(examId)}/analyze`).then((r) => r.data);

export const generateExamSummary = (examId) =>
  api.post(`${BASE}/${encodeURIComponent(examId)}/generate-summary`).then((r) => r.data);

export const evaluateExamSummary = (examId) =>
  api.post(`${BASE}/${encodeURIComponent(examId)}/evaluate-summary`).then((r) => r.data);

export const reviseExamSummary = (examId, feedback = null) =>
  api
    .post(`${BASE}/${encodeURIComponent(examId)}/revise-summary`, { feedback })
    .then((r) => r.data);

export const submitExamReview = (examId, payload) =>
  api.post(`${BASE}/${encodeURIComponent(examId)}/review`, payload).then((r) => r.data);

export const approveExamReport = (examId, payload) =>
  api.post(`${BASE}/${encodeURIComponent(examId)}/approve`, payload).then((r) => r.data);

export const publishExamReport = (examId, payload) =>
  api.post(`${BASE}/${encodeURIComponent(examId)}/publish`, payload).then((r) => r.data);
