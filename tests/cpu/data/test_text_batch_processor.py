"""The raw-text batch map gives every document what tokenizing it alone gives: its ids, EOS, the cap, the rejection
row for empty or missing text, in batch order."""

import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_TEXTS = [
    "Two plus two is four.",
    "",
    None,
    "  leading spaces and\nnew lines\tand tabs ",
    "naïve café — 東京 🙂 " * 20,
    "x",
]


def _alone(tokenizer, text, cap, add_eos):
    if not isinstance(text, str) or not text:
        return build_rejection_row()
    ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    if cap is not None:
        ids = ids[:cap]
    ids = ids + [tokenizer.eos_token_id] if add_eos else ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


@pytest.mark.parametrize(("truncate", "append_eos"), [(False, True), (True, True), (True, False)])
def test_batch_matches_each_document_tokenized_alone(truncate, append_eos):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    max_length = 16
    process = build_text_batch_processor(tokenizer, max_length, append_eos=append_eos, truncate=truncate)
    cap = (max_length - 1 if append_eos else max_length) if truncate else None

    out = process({"text": _TEXTS, "id": list(range(len(_TEXTS)))})

    expected = [_alone(tokenizer, text, cap, append_eos) for text in _TEXTS]
    assert out["input_ids"] == [row["input_ids"] for row in expected]
    assert out["attention_mask"] == [row["attention_mask"] for row in expected]
    assert any(len(ids) > max_length for ids in out["input_ids"]) is not truncate


def test_batch_of_only_rejected_rows_and_missing_field():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    process = build_text_batch_processor(tokenizer, 16)
    rejection = build_rejection_row()

    assert process({"text": ["", None]}) == {"input_ids": [rejection["input_ids"]] * 2, "attention_mask": [[0]] * 2}
    assert process({"body": ["words"]})["input_ids"] == [rejection["input_ids"]]


def test_tokenize_dataset_text_mode_keeps_order_across_batches():
    """More rows than one map batch, with rejected rows scattered: the kept rows come back in source order."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = [f"document number {i}" if i % 7 else "" for i in range(2500)]
    config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=2)

    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), tokenizer, config)

    expected = [_alone(tokenizer, text, 63, True)["input_ids"] for text in texts if text]
    assert tokenized["input_ids"] == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
