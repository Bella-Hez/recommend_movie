import pandas as pd

from movierec.data import IdMap, build_matrix


def make_train() -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": [10, 10, 20, 30],
        "movie_id": [100, 200, 100, 300],
        "rating": [5.0, 3.0, 4.0, 4.5],
    })


def test_idmap_roundtrip():
    ids = IdMap.from_frame(make_train())
    assert list(ids.user_ids) == [10, 20, 30]
    assert ids.item_index[200] == 1
    assert ids.movie_id(ids.item_index[300]) == 300


def test_build_matrix_keeps_only_likes():
    train = make_train()
    X = build_matrix(train, IdMap.from_frame(train))
    assert X.shape == (3, 3)          # 사용자 3명 × 영화 3편
    assert X.nnz == 3                  # 4점 이상인 평점 3개 (3.0점은 제외)
    assert X[0, 1] == 0                # 사용자 10의 영화 200은 3.0점이라 빈칸
    assert X[2, 2] == 1                # 사용자 30의 영화 300은 4.5점
