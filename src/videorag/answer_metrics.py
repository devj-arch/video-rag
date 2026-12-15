"""Answer-level metrics (step 3c), computed without an LLM judge.

Each eval question becomes one AnswerRecord. Two families of metrics:

Refusal: did the model refuse exactly when it should?
    refusal_recall      = refused unanswerable / all unanswerable      (higher is better)
    false_refusal_rate  = refused answerable   / all answerable        (lower is better)

Citations: when the model answered an answerable question, did it point at the right place?
A cited source is "relevant" if it overlaps the gold span (eval_metrics.is_relevant), so this
checks grounding against the timestamps you labelled, not against the model's own opinion.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class AnswerRecord:
    id: str
    kind: str
    answerable: bool
    refused: bool
    cited_relevant: list[bool]  # one entry per VALID cited source: does it overlap the gold span?
    n_unknown: int  # number of distinct cited ids that were never given to the model


def refusal_stats(records: list[AnswerRecord]) -> dict[str, float]:
    """Returns {"refusal_recall", "false_refusal_rate", "n_answerable", "n_unanswerable"}.

    A rate whose denominator is 0 is reported as 0.0.
    """
    # TODO: implement
    raise NotImplementedError


def citation_stats(records: list[AnswerRecord]) -> dict[str, float]:
    """Citation quality, over ANSWERED (not refused) records. Returns:

    "n_answered"          number of answerable records that were answered
    "cited_any"           of those, fraction with >= 1 valid citation
    "citation_hit"        of those, fraction where >= 1 cited source is relevant
    "citation_precision"  mean of (relevant cited / valid cited), over answered answerable records
                          that have >= 1 valid citation
    "invalid_rate"        fraction of ALL answered records (answerable or not) with n_unknown > 0

    Any fraction whose denominator is 0 is reported as 0.0.
    """
    # TODO: implement
    raise NotImplementedError
