"""MovieLens CSV를 MySQL 테이블에 적재한다.

실행: recommend_movie 폴더에서  uv run python -m movierec.load
여러 번 실행해도 기존 데이터를 지우고 다시 넣으므로 안전하다.
"""
import re
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from movierec.db import engine

RAW = Path("data/raw/ml-latest-small")
YEAR = re.compile(r"\s*\((\d{4})\)\s*$")  # 제목 끝의 "(1995)" 부분


def read_movies() -> pd.DataFrame:
    df = pd.read_csv(RAW / "movies.csv").rename(columns={"movieId": "movie_id"})
    df["release_year"] = df["title"].str.extract(YEAR)[0].astype("Int64")
    df["title"] = df["title"].str.replace(YEAR, "", regex=True).str.strip()
    return df


def split_genres(movies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = movies[["movie_id"]].assign(name=movies["genres"].str.split("|")).explode("name")
    pairs = pairs[pairs["name"] != "(no genres listed)"]
    genres = pd.DataFrame({"name": sorted(pairs["name"].unique())})
    genres["genre_id"] = range(1, len(genres) + 1)
    movie_genres = pairs.merge(genres, on="name")[["movie_id", "genre_id"]].drop_duplicates()
    return genres, movie_genres


def read_ratings() -> pd.DataFrame:
    df = pd.read_csv(RAW / "ratings.csv").rename(columns={"userId": "user_id", "movieId": "movie_id"})
    df["rated_at"] = pd.to_datetime(df["timestamp"], unit="s")
    return df[["user_id", "movie_id", "rating", "rated_at"]]


def read_links() -> pd.DataFrame:
    df = pd.read_csv(RAW / "links.csv", dtype={"imdbId": str})
    return pd.DataFrame({
        "movie_id": df["movieId"],
        "imdb_id": df["imdbId"],
        "tmdb_id": df["tmdbId"].astype("Int64"),
    })


TABLES = ["ratings", "movie_genres", "movie_links", "movies", "genres"]  # 지울 때는 이 순서


def main() -> None:
    movies = read_movies()
    genres, movie_genres = split_genres(movies)
    ratings = read_ratings()
    links = read_links()

    with engine.begin() as conn:
        for table in TABLES:
            conn.execute(text(f"DELETE FROM {table}"))
        genres.to_sql("genres", conn, if_exists="append", index=False)
        movies[["movie_id", "title", "release_year"]].to_sql("movies", conn, if_exists="append", index=False)
        movie_genres.to_sql("movie_genres", conn, if_exists="append", index=False)
        links.to_sql("movie_links", conn, if_exists="append", index=False)
        ratings.to_sql("ratings", conn, if_exists="append", index=False, chunksize=5000, method="multi")

    with engine.connect() as conn:
        for table in reversed(TABLES):
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            print(f"{table:13s} {count:>8,}")


if __name__ == "__main__":
    main()
