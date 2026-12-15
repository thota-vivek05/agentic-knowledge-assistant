
import pytest

from app.evaluation.retrieval_metrics import (
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
    calculate_retrieval_metrics,
    aggregate_retrieval_metrics,
)


RETRIEVED = ["A", "B", "C", "D", "E"]

RELEVANT = ["B", "D"]


def test_hit_at_1():

    assert hit_at_k(
        RETRIEVED, RELEVANT, 1
    ) == 0.0


def test_hit_at_3():

    assert hit_at_k(
        RETRIEVED, RELEVANT, 3
    ) == 1.0


def test_hit_at_5():

    assert hit_at_k(
        RETRIEVED, RELEVANT, 5
    ) == 1.0


def test_precision_at_3():

    assert precision_at_k(
        RETRIEVED, RELEVANT, 3
    ) == pytest.approx(1 / 3)


def test_precision_at_5():

    assert precision_at_k(
        RETRIEVED, RELEVANT, 5
    ) == pytest.approx(2 / 5)


def test_recall_at_3():

    assert recall_at_k(
        RETRIEVED, RELEVANT, 3
    ) == 0.5


def test_recall_at_5():

    assert recall_at_k(
        RETRIEVED, RELEVANT, 5
    ) == 1.0


def test_reciprocal_rank():

    assert reciprocal_rank_at_k(
        RETRIEVED, RELEVANT, 5
    ) == 0.5


def test_reciprocal_rank_first_result():

    assert reciprocal_rank_at_k(
        ["B", "A", "D"],
        RELEVANT,
        3,
    ) == 1.0


def test_reciprocal_rank_no_match():

    assert reciprocal_rank_at_k(
        ["X", "Y", "Z"],
        RELEVANT,
        3,
    ) == 0.0


def test_ndcg_perfect_ranking():

    assert ndcg_at_k(
        ["B", "D", "A"],
        RELEVANT,
        3,
    ) == pytest.approx(1.0)


def test_ndcg_no_match():

    assert ndcg_at_k(
        ["X", "Y", "Z"],
        RELEVANT,
        3,
    ) == 0.0


def test_ndcg_imperfect_ranking():

    score = ndcg_at_k(
        RETRIEVED, RELEVANT, 5
    )

    assert score == pytest.approx(
        0.6509209298
    )


@pytest.mark.parametrize(
    "metric",
    [
        hit_at_k,
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
        ndcg_at_k,
    ],
)
def test_empty_retrieval(metric):

    assert metric(
        [], RELEVANT, 3
    ) == 0.0


@pytest.mark.parametrize(
    "metric",
    [
        hit_at_k,
        precision_at_k,
        recall_at_k,
        reciprocal_rank_at_k,
        ndcg_at_k,
    ],
)
def test_invalid_k(metric):

    with pytest.raises(ValueError):

        metric(
            RETRIEVED, RELEVANT, 0
        )


def test_duplicate_retrieved_ids():

    retrieved = ["B", "B", "B"]

    assert precision_at_k(
        retrieved, RELEVANT, 3
    ) == pytest.approx(1 / 3)

    assert recall_at_k(
        retrieved, RELEVANT, 3
    ) == 0.5

    assert ndcg_at_k(
        retrieved, RELEVANT, 3
    ) <= 1.0


def test_fewer_results_than_k():

    assert precision_at_k(
        ["B"], RELEVANT, 5
    ) == 0.2


def test_calculate_all_metrics():

    metrics = calculate_retrieval_metrics(
        RETRIEVED,
        RELEVANT,
    )

    assert len(metrics) == 15

    assert metrics["hit@1"] == 0.0

    assert metrics["recall@5"] == 1.0

    assert metrics["rr@3"] == 0.5


def test_missing_relevance_labels():

    with pytest.raises(ValueError):

        calculate_retrieval_metrics(
            RETRIEVED,
            [],
        )


def test_aggregate_metrics():

    results = [
        {
            "hit@3": 1.0,
            "precision@3": 1 / 3,
            "rr@3": 1.0,
        },
        {
            "hit@3": 0.0,
            "precision@3": 0.0,
            "rr@3": 0.0,
        },
    ]

    summary = aggregate_retrieval_metrics(
        results
    )

    assert summary["hit@3"] == 0.5

    assert summary["precision@3"] == (
        pytest.approx(1 / 6)
    )

    assert summary["mrr@3"] == 0.5


def test_empty_aggregation():

    assert aggregate_retrieval_metrics(
        []
    ) == {}


def test_inconsistent_metric_keys():

    with pytest.raises(ValueError):

        aggregate_retrieval_metrics(
            [
                {"hit@1": 1.0},
                {"hit@3": 1.0},
            ]
        )
