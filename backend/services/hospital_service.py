"""Hospital management, demo hospital seeding, and affiliation service."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.database.models import Doctor, DoctorHospital, Hospital
from backend.utils.exceptions import ConflictError, InvalidInputError, ResourceNotFoundError
from backend.utils.security import normalize_and_validate_email, validate_phone

logger = logging.getLogger(__name__)

ALLOWED_HOSPITAL_TYPES = {
    "Government Hospital",
    "Private Hospital",
    "Diagnostic Center",
    "Multispeciality Hospital",
    "Independent Clinic",
    "Medical College Hospital",
}

DEMO_HOSPITALS: List[Dict[str, str]] = [
    {
        "hospital_name": "NeuroCare Multispeciality Hospital (Demo)",
        "registration_number": "DEMO-HOSP-NC-0001",
        "hospital_type": "Multispeciality Hospital",
        "address": "101 Demo Healthcare Boulevard, Sector 1",
        "city": "Hyderabad",
        "state": "Telangana",
        "pin_code": "500001",
        "phone": "+91-40-00000001",
        "email": "demo-neurocare@neuroassist.example",
    },
    {
        "hospital_name": "Sunrise Brain and Spine Hospital (Demo)",
        "registration_number": "DEMO-HOSP-SB-0002",
        "hospital_type": "Private Hospital",
        "address": "202 Demo Neuroscience Park",
        "city": "Bengaluru",
        "state": "Karnataka",
        "pin_code": "560001",
        "phone": "+91-80-00000002",
        "email": "demo-sunrise@neuroassist.example",
    },
    {
        "hospital_name": "CityCare Diagnostic Center (Demo)",
        "registration_number": "DEMO-HOSP-CC-0003",
        "hospital_type": "Diagnostic Center",
        "address": "303 Demo Imaging Lane",
        "city": "Chennai",
        "state": "Tamil Nadu",
        "pin_code": "600001",
        "phone": "+91-44-00000003",
        "email": "demo-citycare@neuroassist.example",
    },
    {
        "hospital_name": "Central Government Demo Hospital (Demo)",
        "registration_number": "DEMO-HOSP-CG-0004",
        "hospital_type": "Government Hospital",
        "address": "404 Demo Civic Medical Road",
        "city": "New Delhi",
        "state": "Delhi",
        "pin_code": "110001",
        "phone": "+91-11-00000004",
        "email": "demo-centralgov@neuroassist.example",
    },
    {
        "hospital_name": "Advanced MRI Imaging Center (Demo)",
        "registration_number": "DEMO-HOSP-AM-0005",
        "hospital_type": "Diagnostic Center",
        "address": "505 Demo Radiology Plaza",
        "city": "Mumbai",
        "state": "Maharashtra",
        "pin_code": "400001",
        "phone": "+91-22-00000005",
        "email": "demo-advancedmri@neuroassist.example",
    },
]


def generate_hospital_code(db: Session) -> str:
    """Generate sequential readable hospital code like NA-HOSP-0001."""
    max_id = db.scalar(select(func.max(Hospital.id))) or 0
    return f"NA-HOSP-{max_id + 1:04d}"


def serialize_hospital(hospital: Hospital) -> Dict[str, Any]:
    return {
        "id": hospital.id,
        "hospital_code": hospital.hospital_code,
        "hospital_name": hospital.hospital_name,
        "registration_number": hospital.registration_number,
        "hospital_type": hospital.hospital_type,
        "address": hospital.address,
        "city": hospital.city,
        "state": hospital.state,
        "pin_code": hospital.pin_code,
        "phone": hospital.phone,
        "email": hospital.email,
        "verification_status": hospital.verification_status,
        "is_active": bool(hospital.is_active),
        "is_demo": bool(hospital.is_demo),
        "created_at": hospital.created_at.isoformat() if hospital.created_at else None,
    }


def seed_demo_hospitals(db: Session) -> int:
    """Idempotently seed fictional demo hospitals (clearly marked is_demo=True)."""
    created = 0
    for spec in DEMO_HOSPITALS:
        existing = db.scalar(
            select(Hospital).where(
                Hospital.registration_number == spec["registration_number"]
            )
        )
        if existing:
            continue
        hospital = Hospital(
            hospital_code=generate_hospital_code(db),
            hospital_name=spec["hospital_name"],
            registration_number=spec["registration_number"],
            hospital_type=spec["hospital_type"],
            address=spec["address"],
            city=spec["city"],
            state=spec["state"],
            pin_code=spec["pin_code"],
            phone=spec["phone"],
            email=spec["email"],
            verification_status="verified",
            is_active=True,
            is_demo=True,
        )
        db.add(hospital)
        db.flush()
        created += 1

    if created:
        db.commit()
        logger.info("Seeded %d fictional demo hospitals.", created)
    return created


def list_hospitals(
    db: Session,
    *,
    verified_only: bool = True,
    active_only: bool = True,
    status_filter: Optional[str] = None,
) -> List[Hospital]:
    stmt = select(Hospital)
    if verified_only:
        stmt = stmt.where(Hospital.verification_status == "verified")
    if status_filter:
        stmt = stmt.where(Hospital.verification_status == status_filter.lower())
    if active_only:
        stmt = stmt.where(Hospital.is_active.is_(True))
    return list(db.scalars(stmt.order_by(Hospital.hospital_name.asc())).all())


def get_hospital_by_id(db: Session, hospital_id: int) -> Hospital:
    hospital = db.get(Hospital, hospital_id)
    if not hospital:
        raise ResourceNotFoundError(f"Hospital #{hospital_id} was not found.")
    return hospital


def register_hospital_request(
    db: Session,
    *,
    hospital_name: str,
    registration_number: str,
    hospital_type: str,
    address: str,
    city: str,
    state: str,
    pin_code: str,
    phone: str,
    email: str,
) -> Hospital:
    """Create a new hospital registration request (always starts as pending)."""
    name = (hospital_name or "").strip()
    reg_no = (registration_number or "").strip().upper()
    h_type = (hospital_type or "").strip()
    if not name or len(name) < 3:
        raise InvalidInputError("Hospital name must be at least 3 characters.")
    if not reg_no:
        raise InvalidInputError("Hospital registration number is required.")
    if h_type not in ALLOWED_HOSPITAL_TYPES:
        raise InvalidInputError(
            f"Hospital type must be one of: {', '.join(sorted(ALLOWED_HOSPITAL_TYPES))}."
        )
    norm_email = normalize_and_validate_email(email)
    norm_phone = validate_phone(phone)

    duplicate = db.scalar(
        select(Hospital).where(Hospital.registration_number == reg_no)
    )
    if duplicate:
        raise ConflictError(
            f"A hospital with registration number '{reg_no}' is already registered.",
            error_code="duplicate_hospital",
        )

    hospital = Hospital(
        hospital_code=generate_hospital_code(db),
        hospital_name=name,
        registration_number=reg_no,
        hospital_type=h_type,
        address=address.strip(),
        city=city.strip(),
        state=state.strip(),
        pin_code=pin_code.strip(),
        phone=norm_phone,
        email=norm_email,
        verification_status="pending",
        is_active=True,
        is_demo=False,
    )
    db.add(hospital)
    db.commit()
    db.refresh(hospital)
    return hospital


def get_doctor_affiliations(db: Session, doctor: Doctor) -> List[Dict[str, Any]]:
    rows = db.scalars(
        select(DoctorHospital)
        .where(DoctorHospital.doctor_id == doctor.id)
        .order_by(DoctorHospital.created_at.desc())
    ).all()
    results: List[Dict[str, Any]] = []
    for aff in rows:
        hospital = db.get(Hospital, aff.hospital_id)
        if hospital:
            results.append(
                {
                    "affiliation_id": aff.id,
                    "affiliation_status": aff.affiliation_status,
                    "created_at": aff.created_at.isoformat() if aff.created_at else None,
                    "hospital": serialize_hospital(hospital),
                }
            )
    return results
