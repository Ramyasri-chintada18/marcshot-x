import { apiV1, formatApiError } from "./api";

export async function getHospitals() {
  try {
    const res = await apiV1.get("/hospitals");
    return res.data?.items || [];
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to load registered hospitals."));
  }
}

export async function getHospitalById(hospitalId) {
  const res = await apiV1.get(`/hospitals/${hospitalId}`);
  return res.data;
}

export async function registerHospital(payload) {
  try {
    const res = await apiV1.post("/hospitals/register", payload);
    return res.data;
  } catch (err) {
    throw new Error(formatApiError(err, "Failed to submit hospital registration."));
  }
}

export async function getMyAffiliations() {
  const res = await apiV1.get("/hospitals/my-affiliations");
  return res.data;
}
