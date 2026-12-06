import math

import pandas as pd
import pytest

from movierec.metrics import catalog_coverage, evaluate, ndcg_at_k, recall_at_k, relevant_items


def test_recall_basic():
    # 정답 3개(2, 5, 9) 중 상위 5개 추천에 2와 5가 있다 → 2/3
    assert recall_at_k([1, 2, 3, 4, 5], {2, 5, 9}, k=5) == pytest.approx(2 / 3)


def test_recall_when_relevant_more_than_k():
    # 정답이 3개인데 k=2면 최대 2개만 맞힐 수 있다 → 2/2 = 1.0
    assert recall_at_k([1, 2], {1, 2, 3}, k=2) == pytest.approx(1.0)


def test_ndcg_perfect():
    assert ndcg_at_k([2, 5, 9], {2, 5, 9}, k=3) == pytest.approx(1.0)


def test_ndcg_hit_at_second_place():
    # 정답 1개가 2위에 있다 → (1/log2(3)) / 1
    assert ndcg_at_k([1, 2, 3], {2}, k=3) == pytest.approx(1 / math.log2(3))


def test_no_hits_and_no_relevant():
    assert recall_at_k([1, 2, 3], {7}, k=3) == 0.0
    assert ndcg_at_k([1, 2, 3], {7}, k=3) == 0.0
    assert recall_at_k([1, 2, 3], set(), k=3) == 0.0


def test_coverage():
    # 추천된 서로 다른 영화 {1, 2, 3} / 전체 10편 → 0.3
    assert catalog_coverage([[1, 2], [2, 3]], n_items=10) == pytest.approx(0.3)


def test_relevant_items_uses_threshold_and_split():
    df = pd.DataFrame({
        "user_id": [1, 1, 1, 2],
        "movie_id": [10, 20, 30, 10],
        "rating": [4.0, 3.5, 5.0, 4.5],
        "split": ["test", "test", "train", "test"],
    })
    # 사용자 1: test이면서 4.0 이상인 영화는 10번뿐(30번은 train이라 제외)
    assert relevant_items(df) == {1: {10}, 2: {10}}


def test_evaluate_averages_users():
    recs = {1: [10, 99], 2: [99, 10]}
    relevant = {1: {10}, 2: {10}, 3: set()}   # 사용자 3은 정답이 없어 제외
    result = evaluate(recs, relevant, n_items=100, k=2)
    assert result["n_users"] == 2
    assert result["recall@2"] == pytest.approx(1.0)
    assert result["ndcg@2"] == pytest.approx((1 + 1 / math.log2(3)) / 2)
