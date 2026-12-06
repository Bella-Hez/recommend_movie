"""평점을 사용자마다 시간순으로 학습/검증/테스트로 나눈다.

실행: recommend_movie 폴더에서  uv run python -m movierec.split
결과: data/processed/ratings_split.csv  (모든 모델이 이 파일 하나를 같이 쓴다)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from movierec.db import engine

OUT = Path("data/processed")
TEST_RATIO = 0.2
VALID_RATIO = 0.1
# 학습(train) = 나머지 전부 = 약 70%

def load_ratings() -> pd.DataFrame:
    df = pd.read_sql("SELECT user_id, movie_id, rating, rated_at FROM ratings", engine)
    df["rating"] = df["rating"].astype(float)
    return df


def split_by_time(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["user_id", "rated_at", "movie_id"]).reset_index(drop=True)
    pos = df.groupby("user_id").cumcount()                      # 그 사람 안에서 몇 번째 평점인지 (0부터)
    n = df.groupby("user_id")["movie_id"].transform("size")    # 그 사람의 전체 평점 수
    n_test = np.ceil(n * TEST_RATIO).astype(int)
    n_valid = np.ceil(n * VALID_RATIO).astype(int)

    df["split"] = "train"
    df.loc[pos >= n - n_test - n_valid, "split"] = "valid"
    df.loc[pos >= n - n_test, "split"] = "test"
    return df


def check(df: pd.DataFrame) -> None:
    """분할이 규칙대로 됐는지 확인한다. 틀리면 에러를 낸다."""
    assert df.groupby("user_id")["split"].nunique().eq(3).all(), "세 묶음이 다 없는 사용자가 있다"
    t = df.groupby(["user_id", "split"])["rated_at"].agg(["min", "max"]).unstack()
    assert (t[("max", "train")] <= t[("min", "valid")]).all(), "학습에 검증보다 늦은 평점이 있다"
    assert (t[("max", "valid")] <= t[("min", "test")]).all(), "검증에 테스트보다 늦은 평점이 있다"


def main() -> None:
    df = split_by_time(load_ratings())
    check(df)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "ratings_split.csv", index=False)

    print(df["split"].value_counts().reindex(["train", "valid", "test"]))
    train_movies = set(df.loc[df["split"] == "train", "movie_id"])
    test = df[df["split"] == "test"]
    unseen = (~test["movie_id"].isin(train_movies)).mean()
    print(f"테스트 평점 중 학습에 한 번도 안 나온 영화: {unseen:.1%}")


if __name__ == "__main__":
    main()
