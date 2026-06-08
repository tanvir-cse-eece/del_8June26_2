from realrf.selection import select_fraction, split_grouped_items


def test_select_fraction_is_exact_and_deterministic_per_group() -> None:
    items = [f"class-{group}/item-{index}" for group in range(3) for index in range(100)]
    first = select_fraction(
        items,
        fraction=0.10,
        seed=7,
        identity=str,
        group=lambda item: item.split("/")[0],
    )
    second = select_fraction(
        items,
        fraction=0.10,
        seed=7,
        identity=str,
        group=lambda item: item.split("/")[0],
    )
    assert first == second
    assert len(first) == 30
    assert all(
        sum(item.startswith(f"class-{group}/") for item in first) == 10 for group in range(3)
    )


def test_grouped_split_preserves_all_items() -> None:
    items = [f"class-a/{index}" for index in range(10)]
    assignments = split_grouped_items(
        items,
        seed=11,
        identity=str,
        group=lambda item: item.split("/")[0],
        train_fraction=0.70,
        val_fraction=0.15,
    )
    counts = {
        split: sum(value == split for value in assignments.values())
        for split in ("train", "val", "test")
    }
    assert counts == {"train": 7, "val": 1, "test": 2}
