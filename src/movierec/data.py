"""분할 데이터를 읽고, 모델이 쓰는 번호 매핑과 희소 행렬을 만든다."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

SPLIT = Path("data/processed/ratings_split.csv")
LIKE = 4.0


def load_split() -> pd.DataFrame:
    return pd.read_csv(SPLIT, parse_dates=["rated_at"])


@dataclass
class IdMap:
    """원래 번호(user_id, movie_id) ↔ 행렬 칸 번호(0, 1, 2, ...) 변환표"""
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_index: dict[int, int] = field(init=False)
    item_index: dict[int, int] = field(init=False)

    def __post_init__(self) -> None:
        self.user_index = {int(u): i for i, u in enumerate(self.user_ids)}
        self.item_index = {int(m): i for i, m in enumerate(self.item_ids)}

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "IdMap":
        return cls(np.sort(df["user_id"].unique()), np.sort(df["movie_id"].unique()))

    def movie_id(self, index: int) -> int:
        return int(self.item_ids[index])


def build_matrix(train: pd.DataFrame, ids: IdMap, like: float = LIKE) -> sparse.csr_matrix:
    """사용자 × 영화 희소 행렬. 4점 이상 준 칸만 1."""
    liked = train[(train["rating"] >= like) & train["user_id"].isin(ids.user_index) & train["movie_id"].isin(ids.item_index)]
    rows = liked["user_id"].map(ids.user_index).to_numpy()
    cols = liked["movie_id"].map(ids.item_index).to_numpy()
    values = np.ones(len(liked), dtype=np.float32)
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(ids.user_ids), len(ids.item_ids)))
