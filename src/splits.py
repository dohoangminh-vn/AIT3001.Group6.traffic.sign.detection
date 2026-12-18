"""Membership rules shared by preparation, annotation review and analysis."""


def same_train_pool(actual, expected):
    """Allow repartitioning held-out images, never moving images into training."""
    if "train" not in expected or "train" not in actual:
        return actual == expected
    actual_holdout = set(actual.get("val", [])) | set(actual.get("test", []))
    expected_holdout = set(expected.get("val", [])) | set(expected.get("test", []))
    return set(actual["train"]) == set(expected["train"]) and actual_holdout == expected_holdout


def validate_partition(splits, images):
    if set(splits) not in ({"train", "val"}, {"train", "val", "test"}):
        raise ValueError("Split manifest must partition images into train/val or train/val/test")
    seen, street_sets = set(), {}
    for subset, ids in splits.items():
        if (not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                or len(ids) != len(set(ids)) or seen.intersection(ids)
                or not set(ids).issubset(images)):
            raise ValueError("Split manifest must partition every labeled image exactly once into nonempty sets")
        seen.update(ids)
        streets = {images[i]["street_id"] for i in ids}
        if any(streets & previous for previous in street_sets.values()):
            raise ValueError("Split manifest must not place the same street in multiple splits")
        street_sets[subset] = streets
    if seen != set(images):
        raise ValueError("Split manifest must partition every labeled image exactly once")
    return {name: sorted(ids) for name, ids in splits.items()}, {
        name: sorted(streets) for name, streets in street_sets.items()}
