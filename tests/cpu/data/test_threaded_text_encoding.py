"""Raw text tokenized on worker threads gives the batched map's rows: the same ids, order, rejection rows and column
widths, for tokenizers whose call reaches the backend unchanged; anything else keeps the map."""

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline import threaded_text_encoding
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.pipeline.threaded_text_encoding import coordinated_encode_text, supports_threaded_encoding
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

# Empty and missing documents, a special token written as text, whitespace runs, non-Latin text and long documents,
# repeated past several write batches so each worker covers more than one.
_TEXTS = [
    "Two plus two is four.",
    "",
    None,
    "  leading spaces and\nnew lines\tand tabs ",
    "a special token as text: <|endoftext|> <|im_start|>",
    "naïve café — 東京 🙂 " * 40,
    "x",
] * 400


def _map_rows(dataset, tokenizer, truncate):
    process = build_text_batch_processor(tokenizer, 32, truncate=truncate)
    return coordinated_map(
        dataset, process, desc="reference map", num_proc=2, batched=True, remove_columns=dataset.column_names
    )


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("split_special_tokens", [False, True])
@pytest.mark.parametrize("gigatoken", [False, True])
def test_worker_threads_write_the_batched_maps_rows(truncate, split_special_tokens, gigatoken, monkeypatch, tmp_path):
    """Under gigatoken, in-process batches smaller than the data, so rows are assembled across several calls."""
    if gigatoken:
        pytest.importorskip("gigatoken")
        monkeypatch.setattr(threaded_text_encoding, "BULK_BATCH_ROWS", 1000)
    monkeypatch.setenv("HALO_GIGATOKEN_HF_ENCODE", str(int(gigatoken)))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.split_special_tokens = split_special_tokens
    dataset = Dataset.from_dict({"text": _TEXTS, "id": list(range(len(_TEXTS)))})

    encoded = coordinated_encode_text(
        dataset, tokenizer, 32, "text", append_eos=True, truncate=truncate, desc="threaded test", num_proc=4
    )
    expected = _map_rows(dataset, tokenizer, truncate)

    assert encoded.features == expected.features
    assert encoded.to_list() == expected.to_list()


def test_an_empty_split_comes_back_empty_and_typed():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": ["placeholder"]}).select([])

    encoded = coordinated_encode_text(
        dataset.flatten_indices(), tokenizer, 32, "text", append_eos=True, truncate=False, desc="empty", num_proc=4
    )

    assert len(encoded) == 0
    assert encoded.features == threaded_text_encoding.TEXT_ROW_FEATURES


def test_a_failing_worker_fails_the_operation(monkeypatch):
    def broken_encode(tokenizer):
        def encode(texts):
            raise ValueError("encode broke in the worker")

        return encode

    monkeypatch.setattr(threaded_text_encoding, "_build_backend_encode", broken_encode)
    monkeypatch.setenv("HALO_GIGATOKEN_HF_ENCODE", "0")
    dataset = Dataset.from_dict({"text": ["some words"] * 50})

    with pytest.raises(Exception, match="encode broke in the worker"):
        coordinated_encode_text(
            dataset, load_cached_tokenizer(QWEN3_0_6B), 32, "text", True, False, desc="broken", num_proc=4
        )


def test_a_complete_part_set_is_reused_and_an_incomplete_one_recomputed(monkeypatch, tmp_path):
    """On the forked workers' path, the one that writes several parts."""
    monkeypatch.setenv("HALO_GIGATOKEN_HF_ENCODE", "0")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": [f"document {i}" for i in range(3000)]})
    encodes = []
    real = threaded_text_encoding._encode_into
    monkeypatch.setattr(threaded_text_encoding, "_encode_into", lambda *a: encodes.append(a) or real(*a))

    def run():
        return coordinated_encode_text(dataset, tokenizer, 32, "text", True, False, desc="reuse", num_proc=4)

    first = run().to_list()
    parts = sorted(tmp_path.glob("*_of_*.arrow"))
    assert len(parts) == 2 and len(encodes) == 1

    assert run().to_list() == first
    assert len(encodes) == 1

    parts[1].unlink()
    assert run().to_list() == first
    assert len(encodes) == 2
    assert sorted(tmp_path.glob("*_of_*.arrow")) == parts


def test_parts_split_the_text_bytes_evenly_in_row_order():
    """Long documents up front: an equal row split would give the first worker most of the text."""
    texts = pa.chunked_array([["x" * 1000] * 100, ["y"] * 900, [None, ""] * 50])
    bounds = threaded_text_encoding._bounds_by_text_bytes(texts, 4)

    assert bounds[0] == 0 and bounds[-1] == len(texts)
    assert list(bounds) == sorted(bounds)
    part_bytes = [
        sum(len(t or "") + 1 for t in texts[a:b].to_pylist()) for a, b in zip(bounds, bounds[1:], strict=False)
    ]
    # A whole-row cut lands within one long row of its target on either side.
    assert max(part_bytes) - min(part_bytes) <= 2 * 1001, part_bytes
    assert threaded_text_encoding._bounds_by_text_bytes(texts, 1) == (0, len(texts))
    assert threaded_text_encoding._bounds_by_text_bytes(pa.chunked_array([], pa.string()), 4) == (0, 0)


def test_only_a_stock_fast_tokenizer_qualifies():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    assert supports_threaded_encoding(tokenizer)

    class Rewrites(type(tokenizer)):
        def _encode_plus(self, *args, **kwargs):
            return super()._encode_plus(*args, **kwargs)

    tokenizer.__class__ = Rewrites
    assert not supports_threaded_encoding(tokenizer)
    assert not supports_threaded_encoding(object())


def test_tokenize_dataset_takes_worker_threads_only_where_they_qualify(monkeypatch):
    """The routing: a qualifying text bake goes to worker threads, a one-worker bake or a non-string column keeps the
    map, and both give the same rows."""
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    calls = []
    real = tokenization.coordinated_encode_text
    monkeypatch.setattr(tokenization, "coordinated_encode_text", lambda *a, **k: calls.append(k) or real(*a, **k))
    texts = [text for text in _TEXTS if text]
    dataset = Dataset.from_dict({"text": texts})

    def bake(num_proc):
        config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=num_proc)
        return tokenize_dataset(dataset, tokenizer, config)["input_ids"]

    threaded = bake(num_proc=4)
    assert len(calls) == 1
    assert bake(num_proc=1) == threaded
    assert len(calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
