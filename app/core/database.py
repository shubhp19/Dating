from typing import Dict, List, Tuple
profiles_db: Dict[int, object] = {}
likes_db: List[Tuple[int,int]] = []
_id_counter = 0

def get_next_id() -> int:
    global _id_counter; _id_counter += 1; return _id_counter

async def init_db():
    from app.models.schemas import ProfileCreate, ProfileOut, SeniorityLevel
    seeds = [
        ProfileCreate(name='Anika Sharma',email='anika@demo.com',role='Senior ML Engineer',location='New York',bio='Building NLP pipelines.',skills=['Python','TensorFlow','NLP','MLOps'],domain='FinTech',seniority=SeniorityLevel.senior,interests=['Research','NLP Papers']),
        ProfileCreate(name='Raj Patel',email='raj@demo.com',role='Data Scientist',location='San Francisco',bio='Building rec systems.',skills=['Python','SQL','Scikit-learn','Spark'],domain='E-Commerce',seniority=SeniorityLevel.mid,interests=['Recommendation Systems','Open Source']),
        ProfileCreate(name='Sofia Torres',email='sofia@demo.com',role='ML Research Engineer',location='Boston',bio='PhD dropout turned researcher.',skills=['Python','PyTorch','Computer Vision'],domain='Healthcare',seniority=SeniorityLevel.staff,interests=['Research','AI Ethics']),
    ]
    for p in seeds:
        pid = get_next_id()
        profiles_db[pid] = ProfileOut(id=pid, **p.model_dump())
