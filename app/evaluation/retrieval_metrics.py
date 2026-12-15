
from math import log2
from statistics import mean


def validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be greater than zero.")


def prepare_retrieved_ids(
    retrieved_ids: list[str],
    k: int,
) -> list[str]:

    validate_k(k)

    return retrieved_ids[:k]


def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:

    retrieved = prepare_retrieved_ids(
        retrieved_ids, k
    )

    relevant = set(relevant_ids)

    return float(
        any(chunk_id in relevant for chunk_id in retrieved)
    )


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:

    retrieved = prepare_retrieved_ids(
        retrieved_ids, k
    )

    relevant = set(relevant_ids)

    hits = set(retrieved) & relevant

    return len(hits) / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:

    retrieved = prepare_retrieved_ids(
        retrieved_ids, k
    )

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    hits = set(retrieved) & relevant

    return len(hits) / len(relevant)


def reciprocal_rank_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:

    retrieved = prepare_retrieved_ids(
        retrieved_ids, k
    )

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved, start=1
    ):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:

    retrieved = prepare_retrieved_ids(
        retrieved_ids, k
    )

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    dcg = 0.0

    seen = set()

    for rank, chunk_id in enumerate(
        retrieved, start=1
    ):

        if (
            chunk_id in relevant
            and chunk_id not in seen
        ):
            dcg += 1.0 / log2(rank + 1)

        seen.add(chunk_id)

    ideal_hits = min(len(relevant), k)

    idcg = sum(
        1.0 / log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    return dcg / idcg


def calculate_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, float]:

    if not relevant_ids:
        raise ValueError(
            "Retrieval evaluation requires relevance labels."
        )

    if not k_values:
        raise ValueError(
            "At least one k value is required."
        )

    metrics = {}

    for k in k_values:

        metrics[f"hit@{k}"] = hit_at_k(
            retrieved_ids, relevant_ids, k
        )

        metrics[f"precision@{k}"] = precision_at_k(
            retrieved_ids, relevant_ids, k
        )

        metrics[f"recall@{k}"] = recall_at_k(
            retrieved_ids, relevant_ids, k
        )

        metrics[f"rr@{k}"] = reciprocal_rank_at_k(
            retrieved_ids, relevant_ids, k
        )

        metrics[f"ndcg@{k}"] = ndcg_at_k(
            retrieved_ids, relevant_ids, k
        )

    return metrics


def aggregate_retrieval_metrics(
    results: list[dict[str, float]],
) -> dict[str, float]:

    if not results:
        return {}

    metric_names = set(results[0])

    for result in results:
        if set(result) != metric_names:
            raise ValueError(
                "Inconsistent retrieval metric keys."
            )

    aggregated = {}

    for metric_name in sorted(metric_names):

        output_name = metric_name

        if metric_name.startswith("rr@"):
            output_name = metric_name.replace(
                "rr@", "mrr@", 1
            )

        aggregated[output_name] = mean(
            result[metric_name]
            for result in results
        )

    return aggregated
