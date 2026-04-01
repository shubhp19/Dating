from pydantic import BaseModel, EmailStr, Field
from typing import List, Optional
from enum import Enum

class SeniorityLevel(str, Enum):
    junior="junior"; mid="mid"; senior="senior"; staff="staff"; principal="principal"

LEVEL_MAP = {SeniorityLevel.junior:1,SeniorityLevel.mid:2,SeniorityLevel.senior:3,SeniorityLevel.staff:4,SeniorityLevel.principal:5}

class ProfileCreate(BaseModel):
    name:str; email:EmailStr; role:str; location:str; bio:str
    skills:List[str]=Field(...,min_length=1); domain:str
    seniority:SeniorityLevel; interests:List[str]=Field(...,min_length=1); open_to_collab:bool=True

class ProfileOut(ProfileCreate):
    id:int; embedding:Optional[List[float]]=None
    model_config={"from_attributes":True}

class MatchScore(BaseModel):
    profile_id:int; name:str; role:str; location:str
    total_score:float; skill_score:float; domain_score:float; level_score:float; interest_score:float
    bio:str; skills:List[str]

class LikeRequest(BaseModel):
    liker_id:int; liked_id:int

class MutualMatch(BaseModel):
    user_a_id:int; user_b_id:int; match_score:float
