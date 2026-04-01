"""
ML Matching Engine
------------------
Computes compatibility scores between user profiles using:
  1. Cosine similarity on skill vectors (TF-IDF weighted)
  2. Domain match score
  3. Seniority distance score
  4. Interest overlap (cosine similarity)

Final score = weighted sum of the four dimensions.
"""

import math
from typing import List, Dict, Tuple
from collections import Counter
from app.models.schemas import ProfileOut, MatchScore, LEVEL_MAP


# --- Feature weights (must sum to 1.0) ---
WEIGHTS = {
    "skill":    0.35,
    "domain":   0.25,
    "level":    0.20,
    "interest": 0.20,
}


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def _binary_vector(items: List[str], vocab: List[str]) -> List[float]:
    """Binary bag-of-words vector over a shared vocabulary."""
    item_set = set(i.lower() for i in items)
    return [1.0 if v.lower() in item_set else 0.0 for v in vocab]


def _tfidf_vector(items: List[str], vocab: List[str], idf: Dict[str, float]) -> List[float]:
    """TF-IDF vector: TF is binary (present/absent), IDF from corpus."""
    item_set = set(i.lower() for i in items)
    return [idf.get(v.lower(), 1.0) if v.lower() in item_set else 0.0 for v in vocab]


def _cosine(a: List[float], b: List[float]) -> float:
    dot  = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x ** 2 for x in a))
    mag_b = math.sqrt(sum(x ** 2 for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


# ---------------------------------------------------------------------------
# IDF computation over the corpus
# ---------------------------------------------------------------------------

def _compute_idf(profiles: List[ProfileOut], field: str) -> Dict[str, float]:
    """
    Inverse Document Frequency for a list field (skills / interests).
    Rare skills get higher IDF → matching on them is more meaningful.
    """
    N = len(profiles)
    df: Counter = Counter()
    for p in profiles:
        unique_items = set(i.lower() for i in getattr(p, field))
        df.update(unique_items)
    return {term: math.log((N + 1) / (count + 1)) + 1 for term, count in df.items()}


# ---------------------------------------------------------------------------
# Individual dimension scorers
# ---------------------------------------------------------------------------

def skill_score(
    you: ProfileOut,
    other: ProfileOut,
    vocab: List[str],
    idf: Dict[str, float],
) -> float:
    va = _tfidf_vector(you.skills, vocab, idf)
    vb = _tfidf_vector(other.skills, vocab, idf)
    return _cosine(va, vb)


def domain_score(you: ProfileOut, other: ProfileOut) -> float:
    if you.domain.lower() == other.domain.lower():
        return 1.0
    return 0.2   # partial credit for cross-domain


def level_score(you: ProfileOut, other: ProfileOut) -> float:
    """Seniority gap penalty — same level = 1.0, max gap = 0.0."""
    gap = abs(LEVEL_MAP[you.seniority] - LEVEL_MAP[other.seniority])
    max_gap = max(LEVEL_MAP.values()) - 1   # 4
    return 1.0 - (gap / max_gap)


def interest_score(
    you: ProfileOut,
    other: ProfileOut,
    vocab: List[str],
    idf: Dict[str, float],
) -> float:
    va = _binary_vector(you.interests, vocab)
    vb = _binary_vector(other.interests, vocab)
    return _cosine(va, vb)


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def compute_compatibility(
    you: ProfileOut,
    candidates: List[ProfileOut],
) -> List[MatchScore]:
    """
    Score every candidate against `you` and return ranked MatchScore list.
    """
    # Build shared vocabularies from full corpus (you + candidates)
    all_profiles = [you] + candidates

    skill_idf    = _compute_idf(all_profiles, "skills")
    interest_idf = _compute_idf(all_profiles, "interests")

    skill_vocab    = list(skill_idf.keys())
    interest_vocab = list(interest_idf.keys())

    results: List[MatchScore] = []

    for c in candidates:
        if c.id == you.id:
            continue

        s  = skill_score(you, c, skill_vocab, skill_idf)
        d  = domain_score(you, c)
        lv = level_score(you, c)
        it = interest_score(you, c, interest_vocab, interest_idf)

        total = (
            WEIGHTS["skill"]    * s  +
            WEIGHTS["domain"]   * d  +
            WEIGHTS["level"]    * lv +
            WEIGHTS["interest"] * it
        )

        results.append(MatchScore(
            profile_id   = c.id,
            name         = c.name,
            role         = c.role,
            location     = c.location,
            bio          = c.bio,
            skills       = c.skills,
            total_score  = round(total * 100, 1),
            skill_score  = round(s  * 100, 1),
            domain_score = round(d  * 100, 1),
            level_score  = round(lv * 100, 1),
            interest_score = round(it * 100, 1),
        ))

    # Rank by total score descending
    return sorted(results, key=lambda x: x.total_score, reverse=True)


# ---------------------------------------------------------------------------
# Mutual match detection
# ---------------------------------------------------------------------------

def find_mutual_matches(
    likes: List[Tuple[int, int]]  # list of (liker_id, liked_id)
) -> List[Tuple[int, int]]:
    """Return pairs where both users liked each other."""
    like_set = set(likes)
    return [(a, b) for (a, b) in like_set if (b, a) in like_set and a < b]
