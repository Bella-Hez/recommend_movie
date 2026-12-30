"""영화 추천 API (FastAPI).

실행: uv run uvicorn movierec.api:app --reload
문서: http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from movierec.data import load_split
from movierec.models.als import ALSRecommender


class Movie(BaseModel):
    movie_id: int
    title: str
    release_year: int | None = None


class RecommendRequest(BaseModel):
    movie_ids: list[int] = Field(min_length=1, max_length=20)
    k: int = Field(default=10, ge=1, le=50)


class RecommendResponse(BaseModel):
    recommendations: list[Movie]
    unknown_movie_ids: list[int]


def build_resources(ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    """평점으로 모델을 학습하고, 영화 정보 조회표와 고르기용 목록을 만든다."""
    model = ALSRecommender().fit(ratings)
    movies = movies.set_index("movie_id")
    popular_first = {m: rank for rank, m in enumerate(model.fallback.ranking)}
    known = sorted(model.ids.item_index, key=lambda m: popular_first.get(m, len(popular_first)))
    return {"model": model, "movies": movies, "catalog": [to_movie(movies, m) for m in known]}


def load_resources() -> dict:
    """서버가 켜질 때 한 번: 분할 파일 전체로 학습하고, 영화 정보는 MySQL에서 읽는다."""
    from movierec.db import engine  # DB 접속은 이 함수가 불릴 때만 (테스트는 DB 없이 돌리기 위해)

    movies = pd.read_sql("SELECT movie_id, title, release_year FROM movies", engine)
    return build_resources(load_split(), movies)


def to_movie(movies: pd.DataFrame, movie_id: int) -> Movie:
    row = movies.loc[movie_id]
    year = row["release_year"]
    return Movie(movie_id=int(movie_id), title=row["title"], release_year=None if pd.isna(year) else int(year))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.res = load_resources()
    yield


app = FastAPI(title="Movie Recommender", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "n_movies": len(app.state.res["catalog"])}


@app.get("/movies", response_model=list[Movie])
def list_movies() -> list[Movie]:
    """추천에 쓸 수 있는 영화 전체 (인기순)."""
    return app.state.res["catalog"]


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest) -> RecommendResponse:
    """좋아하는 영화 목록을 받아 비슷한 취향의 영화를 추천한다 (fold-in)."""
    model, movies = app.state.res["model"], app.state.res["movies"]
    unknown = [m for m in req.movie_ids if m not in model.ids.item_index]
    recs = model.recommend_from_items(req.movie_ids, k=req.k)
    return RecommendResponse(
        recommendations=[to_movie(movies, m) for m in recs],
        unknown_movie_ids=unknown,
    )
