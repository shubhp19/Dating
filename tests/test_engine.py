import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.models.schemas import ProfileOut, SeniorityLevel
from app.ml.engine import (
    compute_compatibility,
    find_mutual_matches,
    skill_score,
    domain_score,
    level_score,
)


def make_profile(id, skills, domain, seniority, interests):
    return ProfileOut(
        id=id, name=f"User{id}", email=f"u{id}@test.com",
        role="DS", location="NY", bio="test",
        skills=skills, domain=domain,
        seniority=seniority, interests=interests,
    )


you = make_profile(1,
    skills=["Python", "SQL", "NLP"],
    domain="FinTech",
    seniority=SeniorityLevel.senior,
    interests=["Research", "Open Source"],
)

perfect = make_profile(2,
    skills=["Python", "SQL", "NLP"],
    domain="FinTech",
    seniority=SeniorityLevel.senior,
    interests=["Research", "Open Source"],
)

mismatch = make_profile(3,
    skills=["Java", "Tableau", "Excel"],
    domain="Healthcare",
    seniority=SeniorityLevel.junior,
    interests=["Gaming", "Cooking"],
)


def test_skill_score_perfect():
    vocab = list(set(you.skills + perfect.skills))
    idf = {s.lower(): 1.0 for s in vocab}
    assert skill_score(you, perfect, vocab, idf) == pytest.approx(1.0)


def test_skill_score_no_overlap():
    vocab = list(set(you.skills + mismatch.skills))
    idf = {s.lower(): 1.0 for s in vocab}
    assert skill_score(you, mismatch, vocab, idf) == pytest.approx(0.0)


def test_domain_score_same():
    assert domain_score(you, perfect) == 1.0


def test_domain_score_different():
    assert domain_score(you, mismatch) == 0.2


def test_level_score_same():
    assert level_score(you, perfect) == pytest.approx(1.0)


def test_level_score_max_gap():
    from app.ml.engine import LEVEL_MAP
    junior = make_profile(99, ["Python"], "X", SeniorityLevel.junior, ["X"])
    principal = make_profile(98, ["Python"], "X", SeniorityLevel.principal, ["X"])
    assert level_score(junior, principal) == pytest.approx(0.0)


def test_compute_compatibility_ranking():
    results = compute_compatibility(you, [mismatch, perfect])
    assert results[0].profile_id == perfect.id
    assert results[0].total_score > results[1].total_score


def test_mutual_matches():
    likes = [(1, 2), (2, 1), (1, 3)]
    mutual = find_mutual_matches(likes)
    assert (1, 2) in mutual
    assert (1, 3) not in mutual
