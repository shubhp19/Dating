# DataDate — ML-Powered Dating App for DS/ML Professionals

> A full-stack dating app that uses cosine similarity, TF-IDF weighting, and a multi-dimensional compatibility engine to match Data Science and ML professionals.

---

## Features

- **ML Matching Engine** — TF-IDF weighted cosine similarity on skills + interests, domain match, seniority gap scoring
- **Ranked Recommendations** — profiles sorted by composite compatibility score
- **Mutual Match Detection** — only surfaces matches when both users liked each other
- **FastAPI Backend** — async REST API with auto-generated Swagger docs
- **8 Unit Tests** — covering every scoring dimension and edge case

---

## Project Structure

```
datadate/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app + CORS + router registration
│   │   ├── core/
│   │   │   └── database.py      # In-memory store (swap → PostgreSQL)
│   │   ├── ml/
│   │   │   └── engine.py        # Cosine similarity + TF-IDF matching engine
│   │   ├── models/
│   │   │   └── schemas.py       # Pydantic request/response models
│   │   └── routers/
│   │       ├── auth.py          # Login/register (JWT-ready)
│   │       ├── profiles.py      # CRUD for user profiles
│   │       └── matching.py      # Recommendations, likes, mutual matches
│   └── requirements.txt
├── tests/
│   └── test_engine.py           # Pytest unit tests for the ML engine
├── notebooks/
│   └── eda.ipynb                # (placeholder) EDA on profile data
├── data/
│   └── seed_profiles.json       # Sample profiles for local dev
└── README.md
```

---

## ML Engine: How It Works

Each profile is a **feature vector** across four dimensions:

| Dimension       | Method                          | Weight |
|-----------------|---------------------------------|--------|
| Skill overlap   | TF-IDF cosine similarity        | 35%    |
| Domain match    | Exact match / partial credit    | 25%    |
| Seniority fit   | Linear distance penalty         | 20%    |
| Interest overlap| Binary cosine similarity        | 20%    |

**Final score** = weighted sum → ranked descending → top-k returned.

**TF-IDF note**: Rare skills (e.g. "CUDA", "JAX") get higher IDF weights, so matching on them is more signal than matching on "Python".

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/your-username/datadate
cd datadate/backend
pip install -r requirements.txt

# 2. Run the API
uvicorn app.main:app --reload

# 3. Open Swagger docs
open http://localhost:8000/docs

# 4. Run tests
cd ..
python -m pytest tests/ -v
```

---

## API Endpoints

| Method | Endpoint                              | Description                          |
|--------|---------------------------------------|--------------------------------------|
| POST   | `/profiles/`                          | Create a new user profile            |
| GET    | `/profiles/{id}`                      | Get a profile by ID                  |
| GET    | `/profiles/`                          | List all profiles                    |
| GET    | `/match/recommendations/{id}?top_k=5` | Get ranked compatible profiles       |
| POST   | `/match/like`                         | Record a like between two users      |
| GET    | `/match/mutual-matches/{id}`          | Get mutual matches for a user        |

---

## Example API Call

```bash
# Get top 5 recommendations for user 1
curl http://localhost:8000/match/recommendations/1?top_k=5
```

```json
[
  {
    "profile_id": 2,
    "name": "Anika Sharma",
    "total_score": 82.4,
    "skill_score": 91.0,
    "domain_score": 100.0,
    "level_score": 100.0,
    "interest_score": 45.2
  }
]
```

---

## Roadmap (Next Steps)

- [ ] PostgreSQL + SQLAlchemy ORM (replace in-memory store)
- [ ] JWT authentication with bcrypt password hashing
- [ ] Collaborative filtering with `Implicit` or `Surprise`
- [ ] Sentence-transformers profile embeddings (semantic skill matching)
- [ ] LightGBM re-ranking layer trained on like/pass feedback
- [ ] React + Tailwind frontend
- [ ] Docker Compose for full local stack

---

## Tech Stack

| Layer      | Tech                                     |
|------------|------------------------------------------|
| Backend    | Python 3.12, FastAPI, Pydantic v2        |
| ML Engine  | Pure Python (NumPy-free cosine sim)      |
| Testing    | Pytest                                   |
| Database   | In-memory dict → PostgreSQL (roadmap)    |
| Frontend   | React + Tailwind (roadmap)               |

---

## Author

Built by Shubham as a DS/ML portfolio project demonstrating recommendation system fundamentals.
