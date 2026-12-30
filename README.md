# 영화 추천 챗봇 (진행 중)

MovieLens 평점으로 학습한 ALS 추천 모델을 FastAPI로 서비스하고, Streamlit 화면에서 좋아하는 영화를 고르면 추천해 주는 프로젝트.

## 실행 방법

사전 준비: MySQL 실행, `.env` 작성, `uv sync`, 테이블 생성(`uv run alembic upgrade head`), 데이터 적재(`uv run python -m movierec.load`), 분할(`uv run python -m movierec.split`)

터미널 1: 추천 API (http://127.0.0.1:8000/docs)

```bash
uv run uvicorn movierec.api:app --reload
```

터미널 2: 데모 화면 (http://localhost:8501)

```bash
uv run streamlit run app/streamlit_app.py
```



## 기준선 결과 (ml-latest-small, 사용자별 시간순 분할)

| 모델 | Recall@10 (검증) | NDCG@10 (검증) | 커버리지 (검증) | Recall@10 (테스트) | NDCG@10 (테스트) |
| --- | --- | --- | --- | --- | --- |
| 인기순 | 0.0847 | 0.0686 | 0.81% | 0.0763 | 0.0797 |
| 아이템 kNN | 0.1307 | 0.1053 | 5.90% | 0.1177 | 0.1098 |

- 개인화(아이템 kNN)가 인기순보다 Recall@10이 약 1.5배 높다.
- 인기순은 전체 영화의 1%도 추천하지 못한다. 평점이 인기작에 몰린 데이터 특성(EDA)이 그대로 드러난다.
- 검증과 테스트에서 순위와 차이가 같아 결과가 안정적이다.

ml-latest-small에서 ALS(factors 64, regularization 0.01, alpha 1.0)는 시드 5개 평균 테스트 Recall@10 0.1150 ± 0.0023으로, 아이템 kNN(0.1177)과 통계적으로 비슷했다. 튜닝 때 시드 42의 검증 점수(0.1372)는 시드 평균(0.1282)보다 크게 높았는데, 18개 조합 중 최고를 고르면서 생긴 검증셋 과적합으로 해석했다. ALS는 커버리지가 더 높고(0.063 vs 0.053) 영화 벡터를 다른 기능에 재사용할 수 있어 다음 단계에 사용하며, 4주차 25M 데이터와 하이브리드에서 다시 비교한다.
