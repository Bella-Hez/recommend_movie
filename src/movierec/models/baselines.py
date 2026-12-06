"""기준선 추천 모델: 인기순, 아이템 kNN(코사인 유사도)."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

LIKE = 4.0


class Popularity:
    """4점 이상을 가장 많이 받은 영화 순서대로 추천한다."""

    def fit(self, train: pd.DataFrame) -> "Popularity":
        liked = train[train["rating"] >= LIKE]
        self.ranking = liked["movie_id"].value_counts().index.to_numpy()
        self.seen = train.groupby("user_id")["movie_id"].apply(set).to_dict()
        return self

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        seen = self.seen.get(user_id, set())
        recs = []
        for movie in self.ranking:
            if movie not in seen:
                recs.append(int(movie))
                if len(recs) == k:
                    break
        return recs


class ItemKNN:
    """내가 좋아한 영화와 '같은 사람들이 좋아한' 영화를 추천한다."""

    def fit(self, train: pd.DataFrame) -> "ItemKNN":
        liked = train[train["rating"] >= LIKE]
        users = np.sort(train["user_id"].unique())
        self.items = np.sort(liked["movie_id"].unique())
        self.user_idx = {u: i for i, u in enumerate(users)}
        self.item_idx = {m: i for i, m in enumerate(self.items)}

        rows = liked["user_id"].map(self.user_idx).to_numpy()
        cols = liked["movie_id"].map(self.item_idx).to_numpy()
        values = np.ones(len(liked), dtype=np.float32)
        self.X = sparse.csr_matrix((values, (rows, cols)), shape=(len(users), len(self.items)))

        Xn = normalize(self.X, axis=0)        # 영화마다 벡터 길이를 1로 맞춤
        self.S = (Xn.T @ Xn).tocsr()          # 영화 × 영화 코사인 유사도
        self.S.setdiag(0)                     # 자기 자신과의 유사도는 빼기
        self.S.eliminate_zeros()

        self.seen = train.groupby("user_id")["movie_id"].apply(set).to_dict()
        self.fallback = Popularity().fit(train)
        return self

    def recommend(self, user_id: int, k: int = 10) -> list[int]:
        u = self.user_idx.get(user_id)
        if u is None or self.X[u].nnz == 0:   # 좋아한 영화가 없으면 인기순으로 대신
            return self.fallback.recommend(user_id, k)

        scores = (self.X[u] @ self.S).toarray().ravel()
        seen_idx = [self.item_idx[m] for m in self.seen.get(user_id, ()) if m in self.item_idx]
        scores[seen_idx] = -np.inf

        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        recs = [int(self.items[i]) for i in top if scores[i] > 0]

        if len(recs) < k:                     # 비슷한 영화가 부족하면 인기순으로 채우기
            for movie in self.fallback.recommend(user_id, k * 2):
                if movie not in recs:
                    recs.append(movie)
                if len(recs) == k:
                    break
        return recs
