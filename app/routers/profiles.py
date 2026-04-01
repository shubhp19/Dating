from fastapi import APIRouter, HTTPException
from app.models.schemas import ProfileCreate, ProfileOut
from app.core.database import profiles_db, get_next_id
router = APIRouter()

@router.post('/', response_model=ProfileOut, status_code=201)
def create_profile(profile: ProfileCreate):
    pid = get_next_id(); new = ProfileOut(id=pid, **profile.model_dump()); profiles_db[pid] = new; return new

@router.get('/{profile_id}', response_model=ProfileOut)
def get_profile(profile_id: int):
    if profile_id not in profiles_db: raise HTTPException(status_code=404, detail='Not found')
    return profiles_db[profile_id]

@router.get('/', response_model=list[ProfileOut])
def list_profiles(): return list(profiles_db.values())
