"""ALS 행렬 분해 추천 모델 (implicit 라이브러리)."""
import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from scipy import sparse

from movierec.data import IdMap, build_matrix
from movierec.models.baselines import Popularity


class ALSRecommender:
    def __init__(self, factors: int = 64, regularization: float = 0.01,
                 alpha: float = 1.0, iterations: int = 20, seed: int = 42):
        self.params = dict(factors=factors, regularization=regularization,
                           alpha=alpha, iterations=iterations, random_state=seed)

    def fit(self, train: pd.DataFrame) -> "ALSRecommender":
        self.ids = IdMap.from_frame(train)
        self.X = build_matrix(train, self.ids)
        self.model = AlternatingLeastSquares(**self.params)
        self.model.fit(self.X, show_progress=False)
        self.seen = train.groupby("user_id")["movie_id"].apply(set).to_dict()
        self.fallback = Popularity().fit(train)
        return self

    def _top_k(self, scores: np.ndarray, k: int) -> list[int]:
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [self.ids.movie_id(i) for i in top]

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        u = self.ids.user_index.get(user_id)
        if u is None or self.X[u].nnz == 0:          # 좋아한 영화가 없으면 인기순
            return self.fallback.recommend(user_id, k)

        scores = self.model.item_factors @ self.model.user_factors[u]
        seen_idx = [self.ids.item_index[m] for m in self.seen.get(user_id, ()) if m in self.ids.item_index]
        scores[seen_idx] = -np.inf
        return self._top_k(scores, k)

    def recommend_from_items(self, movie_ids: list[int], k: int = 10) -> list[int]:
        """학습 데이터에 없는 새 사용자: 좋아하는 영화 몇 편만으로 추천한다 (fold-in)."""
        idx = sorted({self.ids.item_index[m] for m in movie_ids if m in self.ids.item_index})
        if not idx:                                   # 아는 영화가 하나도 없으면 인기순
            return [m for m in self.fallback.recommend(-1, k + len(movie_ids)) if m not in movie_ids][:k]

        row = sparse.csr_matrix(
            (np.ones(len(idx), dtype=np.float32), ([0] * len(idx), idx)),
            shape=(1, len(self.ids.item_ids)),
        )
        user_vector = self.model.recalculate_user(0, row)

        scores = self.model.item_factors @ user_vector
        scores[idx] = -np.inf
        return self._top_k(scores, k)
