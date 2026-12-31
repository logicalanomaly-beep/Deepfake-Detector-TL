
import json
import random

from pathlib import Path
from collections import Counter


DATASET = Path("datasets/faceforensics")

OUTPUT = Path("outputs/benchmark_manifest.json")

SEED = 42

DEVELOPMENT_FRACTION = 0.5

# Source IDs used in previous experiments.
# Add any other previously examined FF++ source IDs.

SEEN_IDS = {
    "183",
    "828",
    "241",
    "210"
}


def load_source_groups():

    groups = {}

    for split in ["train", "val", "test"]:

        path = DATASET / "splits" / f"{split}.json"

        with open(path) as file:
            pairs = json.load(file)

        for pair in pairs:

            first, second = pair

            group = "_".join(sorted(pair))

            for source_id in [first, second]:

                if (
                    source_id in groups
                    and groups[source_id] != group
                ):

                    raise ValueError(
                        "Overlapping source groups"
                    )

                groups[source_id] = group

    return groups


def collect_samples(groups):

    folders = {
        "Real": (
            DATASET /
            "original_sequences/youtube/c23/videos"
        ),
        "Fake": (
            DATASET /
            "manipulated_sequences/Deepfakes/c23/videos"
        )
    }

    samples = []

    for actual, folder in folders.items():

        if not folder.is_dir():

            raise FileNotFoundError(folder)

        for path in sorted(folder.glob("*.mp4")):

            source_ids = path.stem.split("_")

            expected = 1 if actual == "Real" else 2

            if len(source_ids) != expected:

                raise ValueError(
                    f"Unexpected filename: {path}"
                )

            source_groups = {
                groups[source_id]
                for source_id in source_ids
            }

            if len(source_groups) != 1:

                raise ValueError(
                    f"Unexpected source pairing: {path}"
                )

            samples.append({
                "path": str(path),
                "actual": actual,
                "group": source_groups.pop()
            })

    if not samples:

        raise ValueError("No videos found")

    return samples


def split_samples(samples, groups):

    forced_development = {
        groups[source_id]
        for source_id in SEEN_IDS
    }

    all_groups = {
        sample["group"]
        for sample in samples
    }

    forced_development &= all_groups

    remaining_groups = sorted(
        all_groups - forced_development
    )

    counts = Counter(
        sample["actual"]
        for sample in samples
    )

    if counts["Real"] < 2 or counts["Fake"] < 2:

        raise ValueError(
            "More videos of both classes are required"
        )

    rng = random.Random(SEED)

    best_groups = None
    best_error = float("inf")

    # Search for a reasonably balanced group split.
    # No model predictions are used here.

    for _ in range(200):

        development_groups = (
            forced_development.copy()
        )

        for group in remaining_groups:

            if rng.random() < DEVELOPMENT_FRACTION:

                development_groups.add(group)

        development_counts = Counter(
            sample["actual"]
            for sample in samples
            if sample["group"] in development_groups
        )

        valid = all(
            0 < development_counts[label] < counts[label]
            for label in ["Real", "Fake"]
        )

        if not valid:
            continue

        error = sum(
            abs(
                development_counts[label]
                / counts[label]
                - DEVELOPMENT_FRACTION
            )
            for label in ["Real", "Fake"]
        )

        if error < best_error:

            best_error = error
            best_groups = development_groups

    if best_groups is None:

        raise ValueError(
            "Could not create a balanced group split. "
            "Download more source groups."
        )

    for sample in samples:

        sample["split"] = (
            "development"
            if sample["group"] in best_groups
            else "test"
        )

    return samples


def main():

    if OUTPUT.exists():

        raise FileExistsError(
            "Manifest already exists. "
            "Do not recreate it after evaluation."
        )

    groups = load_source_groups()

    samples = collect_samples(groups)

    samples = split_samples(samples, groups)

    development_groups = {
        sample["group"]
        for sample in samples
        if sample["split"] == "development"
    }

    test_groups = {
        sample["group"]
        for sample in samples
        if sample["split"] == "test"
    }

    assert development_groups.isdisjoint(test_groups)

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT, "w") as file:

        json.dump({
            "seed": SEED,
            "previously_seen_ids": sorted(SEEN_IDS),
            "samples": samples
        }, file, indent=4)

    print("Total videos:", len(samples))

    for split in ["development", "test"]:

        subset = [
            sample
            for sample in samples
            if sample["split"] == split
        ]

        counts = Counter(
            sample["actual"]
            for sample in subset
        )

        print(f"\n{split.upper()}")
        print("Total:", len(subset))
        print("Real:", counts["Real"])
        print("Fake:", counts["Fake"])

    print("\nSource-group overlap: 0")

    print("Manifest saved to:", OUTPUT)


if __name__ == "__main__":
    main()
