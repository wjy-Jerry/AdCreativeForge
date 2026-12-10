from copy import deepcopy
import hashlib
from itertools import product

import pytest

from adcreativeforge.copygen import prompt_for, screen
from adcreativeforge.data import group_products, validate_manifest
from adcreativeforge.metrics import summarize
from adcreativeforge.review import rank_correlation
from adcreativeforge.visual import ARMS, prompts


def test_group_links_transitively_by_images_and_model():
    entries = [
        {"item_id": "A", "main_image_id": "x"},
        {"item_id": "B", "main_image_id": "y", "other_image_id": ["x"],
         "brand": [{"value": "Brand"}], "model_number": [{"value": "99"}]},
        {"item_id": "C", "main_image_id": "z", "brand": [{"value": "brand"}],
         "model_number": [{"value": "99"}]},
        {"item_id": "D", "main_image_id": "w"},
    ]
    groups = group_products(entries)
    assert groups["A"] == groups["B"] == groups["C"] != groups["D"]


def example_manifest():
    return [
        {"product_id": split, "product_group": split, "split": split, "views": [
            {"sha256": hashlib.sha256(f"{split}-{i}".encode()).hexdigest()} for i in range(2)
        ]}
        for split in ("train", "val", "test")
    ]


@pytest.mark.parametrize("key", ["product_id", "product_group", "views"])
def test_split_leakage_rejected(key):
    rows = example_manifest()
    validate_manifest(rows)
    rows[2][key] = deepcopy(rows[0][key])
    with pytest.raises(ValueError, match="Split leakage"):
        validate_manifest(rows)


def test_paired_factorial_recovers_known_effect():
    rows = []
    for sku, seed, arm in product(("first", "second"), (1, 2), ARMS):
        signal = float(seed) + 2 * arm.reference
        rows.append({"product_id": sku, "seed": seed, "method": arm.id, "clip": signal,
                     "dino": signal, "score": signal, "seconds": 1, "safety_flagged": False,
                     "ocr": [], "vlm": None, "peak_reserved_mib": 100})
    result = summarize(rows, {"bootstrap_seed": 1, "bootstrap_trials": 20})
    assert result["factorial_effects"]["i"]["clip"]["delta"] == 2
    assert result["factorial_effects"]["p"]["clip"]["delta"] == 0
    assert result["factorial_effects"]["li"]["clip"]["delta"] == 0
    assert result["paired_vs_baseline"]["p1l1i1"]["clip"]["delta"] == 2


def test_copy_checks_facts_and_claim_flags():
    facts = {"color": "blue", "category": "water bottle"}
    assert '"market": "CN"' in prompt_for(facts, "zh", "CN", "通勤", "简洁")[1]["content"]
    assert len({a.id for a in ARMS}) == 8
    assert prompts(facts, False)[0] in prompts(facts, True)[0]
    assert screen("蓝色水瓶，保证不漏", facts, "zh")["heuristic_claim_flags"] == ["absolute", "performance"]
    assert screen("Blue water bottle, 500ml, guaranteed", facts, "en")["heuristic_claim_flags"] == [
        "absolute", "numeric"
    ]


def test_review_correlation_handles_ties_and_undefined():
    assert rank_correlation([1, 1, 3, 4], [2, 2, 5, 6]) == pytest.approx(1)
    assert rank_correlation([1, 1, 1], [1, 2, 3]) is None
