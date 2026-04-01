from fastapi import APIRouter, HTTPException
from typing import List
from app.models.schemas import MatchScore, LikeRequest, MutualMatch
from app.ml.engine import compute_compatibility, find_mutual_matches
from app.core.database import profiles_db, likes_db

router = APIRouter()


@router.get("/recommendations/{profile_id}", response_model=List[MatchScore])
def get_recommendations(profile_id: int, top_k: int = 10):
    """
    Return top-k compatible profiles for the given user,
    ranked by ML compatibility score.
    """
    if profile_id not in profiles_db:
        raise HTTPException(status_code=404, detail="Profile not found")

    you = profiles_db[profile_id]
    candidates = [p for pid, p in profiles_db.items() if pid != profile_id]

    if not candidates:
        return []

    ranked = compute_compatibility(you, candidates)
    return ranked[:top_k]


@router.post("/like", status_code=200)
def like_profile(req: LikeRequest):
    """Record a like action between two users."""
    for pid in [req.liker_id, req.liked_id]:
        if pid not in profiles_db:
            raise HTTPException(status_code=404, detail=f"Profile {pid} not found")

    pair = (req.liker_id, req.liked_id)
    if pair not in likes_db:
        likes_db.append(pair)

    # Check for mutual match
    is_mutual = (req.liked_id, req.liker_id) in likes_db
    return {"liked": True, "mutual_match": is_mutual}


@router.get("/mutual-matches/{profile_id}", response_model=List[MutualMatch])
def get_mutual_matches(profile_id: int):
    """Return all mutual matches for a given user."""
    if profile_id not in profiles_db:
        raise HTTPException(status_code=404, detail="Profile not found")

    user_likes = [pair for pair in likes_db if profile_id in pair]
    mutual_pairs = find_mutual_matches(user_likes)

    results = []
    for (a, b) in mutual_pairs:
        if profile_id not in (a, b):
            continue
        other_id = b if a == profile_id else a
        if other_id not in profiles_db:
            continue

        you   = profiles_db[profile_id]
        other = profiles_db[other_id]
        scores = compute_compatibility(you, [other])
        score  = scores[0].total_score if scores else 0.0

        results.append(MutualMatch(
            user_a_id=profile_id,
            user_b_id=other_id,
            match_score=score
        ))

    return results
