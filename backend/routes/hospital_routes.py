"""Hospital listing, registration request, and doctor affiliation routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database.connection import get_db
from backend.services.hospital_service import (
    get_doctor_affiliations,
    get_hospital_by_id,
    list_hospitals,
    register_hospital_request,
    serialize_hospital,
)
from backend.utils.exceptions import AuthorizationError
from backend.utils.permissions import AuthContext, record_audit_log, require_role

router = APIRouter(prefix="/hospitals", tags=["Hospitals"])


class HospitalRegisterRequest(BaseModel):
    hospital_name: str = Field(..., min_length=3, max_length=200)
    registration_number: str = Field(..., min_length=3, max_length=120)
    hospital_type: str = Field(..., min_length=3, max_length=64)
    address: str = Field(..., min_length=5, max_length=500)
    city: str = Field(..., min_length=2, max_length=100)
    state: str = Field(..., min_length=2, max_length=100)
    pin_code: str = Field(..., min_length=4, max_length=20)
    phone: str = Field(..., min_length=7, max_length=32)
    email: str = Field(..., min_length=5, max_length=255)


@router.get("")
def get_hospitals(db: Session = Depends(get_db)):
    """Public endpoint listing verified, active hospitals for signup/login dropdowns."""
    hospitals = list_hospitals(db, verified_only=True, active_only=True)
    return {"items": [serialize_hospital(h) for h in hospitals], "total": len(hospitals)}


@router.get("/my-affiliations")
def my_affiliations(
    auth: AuthContext = Depends(require_role("doctor")),
    db: Session = Depends(get_db),
):
    """Return all hospital affiliations for the authenticated doctor."""
    if not auth.doctor:
        raise AuthorizationError("Doctor profile not found.")
    items = get_doctor_affiliations(db, auth.doctor)
    return {
        "items": items,
        "active_hospital_id": auth.active_hospital_id,
        "authorized_hospital_ids": sorted(auth.authorized_hospital_ids),
    }


@router.get("/{hospital_id}")
def get_hospital_detail(hospital_id: int, db: Session = Depends(get_db)):
    """Public detail endpoint for a verified active hospital."""
    hospital = get_hospital_by_id(db, hospital_id)
    if hospital.verification_status != "verified" or not hospital.is_active:
        raise AuthorizationError("Hospital is not verified or active.")
    return serialize_hospital(hospital)


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_hospital(
    payload: HospitalRegisterRequest,
    db: Session = Depends(get_db),
):
    """Submit a new hospital registration request for Super Admin verification."""
    hospital = register_hospital_request(db, **payload.model_dump())
    record_audit_log(
        db,
        action="hospital_registration_requested",
        resource_type="hospital",
        resource_id=str(hospital.id),
        hospital_id=hospital.id,
        details={"hospital_name": hospital.hospital_name, "city": hospital.city},
    )
    return {
        "message": (
            "Hospital registration request submitted. "
            "A Super Admin must verify and approve it before clinical use."
        ),
        "hospital": serialize_hospital(hospital),
    }
