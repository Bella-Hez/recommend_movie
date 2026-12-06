"""추천 결과를 채점하는 함수들.

정답(relevant) = 그 사용자가 해당 기간(검증 또는 테스트)에 4.0점 이상 준 영화
"""
import math
from collections.abc import Iterable, Sequence

import pandas as pd

LIKE_THRESHOLD = 4.0


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int = 10) -> float:
    """상위 k개 추천 중 맞힌 정답 수 / min(정답 수, k)"""
    if not relevant:
        return 0.0
    hits = len(set(recommended[:k]) & relevant)
    return hits / min(len(relevant), k)


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int = 10) -> float:
    """맞힌 정답이 위에 있을수록 높은 점수. 0~1."""
    if not relevant:
        return 0.0
    dcg = sum(1 / math.log2(rank + 2) for rank, item in enumerate(recommended[:k]) if item in relevant)
    idcg = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / idcg


def catalog_coverage(all_recommended: Iterable[Sequence[int]], n_items: int, k: int = 10) -> float:
    """전체 영화 중 한 번이라도 추천된 영화의 비율"""
    shown: set[int] = set()
    for recs in all_recommended:
        shown.update(recs[:k])
    return len(shown) / n_items


def relevant_items(df: pd.DataFrame, split: str = "test") -> dict[int, set[int]]:
    """분할 파일에서 사용자별 정답 영화 모음을 만든다."""
    liked = df[(df["split"] == split) & (df["rating"] >= LIKE_THRESHOLD)]
    return liked.groupby("user_id")["movie_id"].apply(set).to_dict()


def evaluate(recs: dict[int, list[int]], relevant: dict[int, set[int]], n_items: int, k: int = 10) -> dict[str, float]:
    """정답이 1개 이상인 사용자만 대상으로 평균 점수를 낸다."""
    users = [u for u, rel in relevant.items() if rel]
    recall = sum(recall_at_k(recs.get(u, []), relevant[u], k) for u in users) / len(users)
    ndcg = sum(ndcg_at_k(recs.get(u, []), relevant[u], k) for u in users) / len(users)
    coverage = catalog_coverage((recs.get(u, []) for u in users), n_items, k)
    return {f"recall@{k}": recall, f"ndcg@{k}": ndcg, "coverage": coverage, "n_users": len(users)}
