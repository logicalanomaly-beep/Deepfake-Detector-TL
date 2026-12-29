
from statistics import mean, median


AGGREGATION_METHODS = (
    "mean",
    "median",
    "max",
    "vote"
)


def aggregate_video(
    result,
    method="mean",
    threshold=0.5,
    min_coverage=0.5
):

    if method not in AGGREGATION_METHODS:
        raise ValueError(
            "Invalid aggregation method"
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1"
        )

    if not 0 <= min_coverage <= 1:
        raise ValueError(
            "Coverage must be between 0 and 1"
        )

    frames = result["frame_results"]

    scores = [
        frame["max_fake_score"]
        for frame in frames
        if frame["max_fake_score"] is not None
    ]

    coverage = result["coverage"]

    summary = {
        "method": method,
        "threshold": threshold,
        "min_coverage": min_coverage,
        "coverage": coverage,
        "analyzed_frames": len(scores),
        "video_score": None,
        "label": "Inconclusive",
        "reason": None,
        "scores": {
            "mean": None,
            "median": None,
            "max": None,
            "vote": None
        },
        "fake_frames": 0,
        "real_frames": 0
    }

    if not scores:

        summary["reason"] = "No analyzable faces"

        return summary

    fake_frames = sum(
        score >= 0.5
        for score in scores
    )

    real_frames = len(scores) - fake_frames

    aggregation_scores = {
        "mean": mean(scores),
        "median": median(scores),
        "max": max(scores),
        "vote": fake_frames / len(scores)
    }

    video_score = aggregation_scores[method]

    summary.update({
        "scores": aggregation_scores,
        "video_score": video_score,
        "fake_frames": fake_frames,
        "real_frames": real_frames
    })

    if coverage < min_coverage:

        summary["reason"] = (
            "Insufficient face detection coverage"
        )

    else:

        summary["label"] = (
            "Fake"
            if video_score >= threshold
            else "Real"
        )

    return summary
