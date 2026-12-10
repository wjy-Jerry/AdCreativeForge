from collections import Counter
import csv

from PIL import Image
import pytest

from adcreativeforge.alignment_protocol import batches, measures, rank_queries, relevance_keys
from adcreativeforge.logo_regions import compare
from adcreativeforge.review_ui import make_packet


def test_equal_descriptions_are_multiple_positives():
    facts = {"color": "red", "category": "shoe"}
    rows = [{"facts": facts, "title": title} for title in ("Model A", "model  a", "Model B")]
    keys = relevance_keys(rows)
    assert keys == [0, 0, 1]
    result = rank_queries([[0.4, 0.9, 0], [0.9, 0.3, 0], [0.65, 0.1, 0.5]], keys)
    assert [row["rank"] for row in result] == [1, 1, 2]
    assert measures([row["rank"] for row in result])["mrr"] == pytest.approx(5 / 6)


def test_hard_sampling_is_reproducible_and_unique():
    examples = list(range(16))
    near = [[j for j in examples if j != i and i // 4 == j // 4] for i in examples]
    first = list(batches(examples, 8, 8, 481, True, near))
    assert first == list(batches(examples, 8, 8, 481, True, near))
    for indices, views in first:
        assert len(set(indices)) == 8
        assert all(v in (0, 1) for v in views)
        assert max(Counter(i // 4 for i in indices).values()) >= 2


def test_logo_comparison_needs_a_shared_normalized_region():
    src = Image.new("RGB", (8, 8), "red")
    candidate = src.copy()
    candidate.putpixel((1, 1), (0, 255, 0))
    left = compare(src, candidate, (0, 0, 0.5, 0.5))
    assert left["exact_rgb_fraction"] == 15 / 16
    assert compare(src, candidate, (0.5, 0.5, 1, 1))["exact_rgb_fraction"] == 1
    with pytest.raises(ValueError, match="Invalid"):
        compare(src, candidate, (0, 0, 2, 1))


def test_offline_review_packet_omits_internal_key(tmp_path):
    source = tmp_path / "v02"
    source.mkdir()
    with (source / "ratings-template.csv").open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([["pair_id"], ["pair7"]])
    for role in ("ref", "left", "right"):
        Image.new("RGB", (4, 4)).save(source / f"pair7-{role}.png")
    (source / "private-key.jsonl").write_text("secret method mapping")
    destination = tmp_path / "v03"
    assert make_packet(source, destination, "test") == 1
    assert not (destination / "private-key.jsonl").exists()
    assert "Export ratings CSV" in (destination / "index.html").read_text(encoding="utf-8")
