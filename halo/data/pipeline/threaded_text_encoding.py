"""Raw-text tokenization on Rust threads, the encode of one batch overlapping the Arrow write of the batch before it:
gigatoken's encoder in this process where it reproduces the tokenizer, its rows assembled in Arrow, else the fast
tokenizer's in worker processes of a few threads each, each worker's rows kept in a cache file of its own."""

import concurrent.futures
import contextlib
import glob
import logging
import multiprocessing
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Features, List, Value, concatenate_datasets
from datasets.arrow_writer import ArrowWriter
from transformers import PreTrainedTokenizerBase
from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline.coordinated_map import coordinated_dataset_operation
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.pipeline.text_rows import build_text_batch_processor, resolve_text_row_bounds
from halo.model_loading.tokenizer_backend import FlatEncode, find_bulk_encoder

logger = logging.getLogger(__name__)

# Rust threads per worker process: on 16 pinned CPUs, 8 workers of 2 threads kept the encode busy while each worker's
# one Python thread converted and wrote its previous batch.
THREADS_PER_WORKER = 2
# Documents per encode call and per written batch, the size ``datasets`` maps a batch at.
BATCH_ROWS = 1000
# Documents per call of gigatoken's encoder, which spreads one call over every thread of this process.
BULK_BATCH_ROWS = 16_000
# The columns and widths the batched map writes for these rows.
TEXT_ROW_FEATURES = Features({"input_ids": List(Value("int32")), "attention_mask": List(Value("int8"))})


@dataclass(frozen=True)
class _EncodeJob:
    dataset: Dataset
    tokenizer: PreTrainedTokenizerBase
    max_length: int
    text_field: str
    append_eos: bool
    truncate: bool
    bounds: tuple[int, ...]
    # gigatoken's encoder, built and checked by find_bulk_encoder, else None.
    encode: FlatEncode | None


# The job a worker reads after the fork, so neither the tokenizer nor the dataset is pickled to it.
_forked_job: _EncodeJob | None = None


def supports_threaded_encoding(tokenizer: Any) -> bool:
    """A fast tokenizer whose call reaches its Rust ``encode_batch`` through the stock ``__call__`` and
    ``_encode_plus``: a class that overrides either, or swaps modes around them, may change the ids on the way. By
    ``type()``, since a proxy may report another ``__class__``."""
    cls = type(tokenizer)
    return (
        issubclass(cls, TokenizersBackend)
        and cls.__call__ is PreTrainedTokenizerBase.__call__
        and cls._encode_plus is TokenizersBackend._encode_plus
        and not hasattr(cls, "_switch_to_input_mode")
    )


def _build_backend_encode(tokenizer: TokenizersBackend):
    """The ids ``tokenizer(texts, add_special_tokens=False, truncation=False)`` returns, from the backend directly: the
    backend state that call sets first, then the batch encode it makes."""
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    backend = tokenizer.backend_tokenizer
    backend.encode_special_tokens = tokenizer.split_special_tokens

    def encode(texts: list[str]) -> list[list[int]]:
        # The fast variant skips the character offsets, which no id depends on: a fifth of the encode on FineWeb-Edu.
        return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]

    return encode


def _bounds_by_text_bytes(texts: pa.ChunkedArray, workers: int) -> tuple[int, ...]:
    """Row bounds cutting ``texts`` into ``workers`` runs in order of about equal bytes: a part's encode time follows
    its text, not its row count, and the slowest part sets the bake's."""
    num_rows = len(texts)
    if workers == 1 or num_rows == 0:
        return (0, num_rows)
    # One byte per row on top of its text keeps a run of empty rows from landing in one part for free.
    cumulative = np.cumsum(pc.add(pc.fill_null(pc.binary_length(texts), 0), 1).to_numpy())
    targets = cumulative[-1] * np.arange(1, workers) / workers
    inner = np.minimum(np.searchsorted(cumulative, targets) + 1, num_rows)
    return (0, *(int(bound) for bound in inner), num_rows)


def _start_worker(threads: int) -> None:
    # The fork leaves the parent's setting behind: only this process's encode runs on threads.
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(threads)


def _bulk_rows(job: _EncodeJob, texts: pa.Array) -> pa.Table:
    """The rows :func:`build_text_batch_processor` maps ``texts`` to, assembled from gigatoken's flat ids in numpy:
    each kept document's ids cut to the cap, then its EOS; a null or empty text the rejection row ``[0]`` / ``[0]``."""
    eos_id, cap = resolve_text_row_bounds(job.tokenizer, job.max_length, job.append_eos, job.truncate)
    if pa.types.is_null(texts.type):
        texts = texts.cast(pa.string())
    kept = pc.fill_null(pc.greater(pc.binary_length(texts), 0), False).to_numpy(zero_copy_only=False)
    offsets, values = job.encode(pc.fill_null(texts, "").to_pylist())
    taken = np.diff(offsets)
    if cap is not None:
        taken = np.minimum(taken, cap)
    taken = np.where(kept, taken, 0)
    lengths = np.where(kept, taken + (eos_id is not None), 1)
    row_offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    row = np.repeat(np.arange(len(lengths)), lengths)
    position = np.arange(row_offsets[-1]) - row_offsets[row]
    from_ids = position < taken[row]
    source = np.minimum(offsets[row] + position, max(len(values) - 1, 0))
    filler = np.where(kept, eos_id if eos_id is not None else 0, 0)[row]
    ids = np.where(from_ids, values[source] if len(values) else 0, filler).astype(np.int32)
    columns = {
        "input_ids": pa.ListArray.from_arrays(row_offsets, ids),
        "attention_mask": pa.ListArray.from_arrays(row_offsets, kept[row].astype(np.int8)),
    }
    return pa.Table.from_pydict(columns, schema=TEXT_ROW_FEATURES.arrow_schema)


def _write_part(path: str, begins: list[int], encode_batch: Callable[[int], pa.Table]) -> int:
    """The batches ``encode_batch`` makes at ``begins``, written to ``path``; returns the rows written."""
    with ArrowWriter(features=TEXT_ROW_FEATURES, path=path) as writer:
        with concurrent.futures.ThreadPoolExecutor(1) as encoder:
            # The encode releases the GIL, so the next batch encodes while this one is written.
            pending = encoder.submit(encode_batch, begins[0]) if begins else None
            for following in begins[1:]:
                batch = pending.result()
                pending = encoder.submit(encode_batch, following)
                writer.write_table(batch)
            if pending is not None:
                writer.write_table(pending.result())
        num_rows, _ = writer.finalize()
    return num_rows


def _encode_part(part: int, path: str) -> int:
    """Rows ``bounds[part]:bounds[part + 1]`` of the forked job, written to ``path``; returns how many."""
    job = _forked_job
    process = build_text_batch_processor(
        job.tokenizer,
        job.max_length,
        text_field=job.text_field,
        append_eos=job.append_eos,
        truncate=job.truncate,
        encode=_build_backend_encode(job.tokenizer),
    )
    texts = job.dataset.data.column(job.text_field)
    start, stop = job.bounds[part], job.bounds[part + 1]
    schema = TEXT_ROW_FEATURES.arrow_schema

    def encode_batch(begin: int) -> pa.Table:
        rows = process({job.text_field: texts.slice(begin, min(BATCH_ROWS, stop - begin)).to_pylist()})
        return pa.Table.from_pydict(rows, schema=schema)

    return _write_part(path, list(range(start, stop, BATCH_ROWS)), encode_batch)


def _encode_bulk(job: _EncodeJob, path: str) -> int:
    """Every row of ``job`` through gigatoken's encoder in this process, written to ``path``; returns how many. Not in a
    forked worker, where gigatoken encodes on the calling thread alone."""
    texts = job.dataset.data.column(job.text_field)

    def encode_batch(begin: int) -> pa.Table:
        return _bulk_rows(job, texts.slice(begin, BULK_BATCH_ROWS).combine_chunks())

    return _write_part(path, list(range(0, len(texts), BULK_BATCH_ROWS)), encode_batch)


def _part_file_name(cache_file_name: str, part: int, parts: int) -> str:
    return f"{cache_file_name.removesuffix('.arrow')}_{part:05d}_of_{parts:05d}.arrow"


def _part_files(cache_file_name: str) -> list[str] | None:
    """The complete set of part files an earlier encode published under ``cache_file_name``, in row order, else
    ``None``."""
    stem = cache_file_name.removesuffix(".arrow")
    found = glob.glob(f"{glob.escape(stem)}_[0-9]*_of_[0-9]*.arrow")
    counts = {int(path.rsplit("_of_", 1)[1].removesuffix(".arrow")) for path in found}
    if len(counts) != 1:
        return None
    (parts,) = counts
    names = [_part_file_name(cache_file_name, part, parts) for part in range(parts)]
    return names if set(names) == set(found) else None


def _encode_into(job: _EncodeJob, cache_file_name: str, workers: int, threads: int) -> list[str]:
    """Every part in its own forked worker, each written to its own file; returns the files in row order. They are
    published together once every part is written, so a set left by a failed run is never read as complete."""
    global _forked_job
    for stale in glob.glob(f"{glob.escape(cache_file_name.removesuffix('.arrow'))}_[0-9]*_of_[0-9]*.arrow*"):
        os.remove(stale)
    names = [_part_file_name(cache_file_name, part, workers) for part in range(workers)]
    staged = [f"{name}.staging" for name in names]
    _forked_job = job
    try:
        if job.encode is not None:
            written = [_encode_bulk(job, staged[0])]
        else:
            with concurrent.futures.ProcessPoolExecutor(
                workers, mp_context=multiprocessing.get_context("fork"), initializer=_start_worker, initargs=(threads,)
            ) as pool:
                written = list(pool.map(_encode_part, range(workers), staged))
        expected = [job.bounds[part + 1] - job.bounds[part] for part in range(workers)]
        if written != expected:
            raise RuntimeError(f"Tokenizing wrote {written} rows per part where the input holds {expected}.")
        for staging, name in zip(staged, names, strict=True):
            os.replace(staging, name)
    finally:
        _forked_job = None
        for staging in staged:
            with contextlib.suppress(FileNotFoundError):
                os.remove(staging)
    return names


def _load_parts(names: list[str]) -> Dataset:
    parts = [Dataset.from_file(name) for name in names]
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def coordinated_encode_text(
    dataset: Dataset,
    tokenizer: TokenizersBackend,
    max_length: int,
    text_field: str,
    append_eos: bool,
    truncate: bool,
    desc: str,
    num_proc: int,
) -> Dataset:
    """COLLECTIVE: the rows :func:`build_text_batch_processor` maps ``dataset`` to, in order and at the widths that
    map writes, tokenized by ``num_proc // THREADS_PER_WORKER`` forked workers of ``THREADS_PER_WORKER`` encode threads
    each. Takes a tokenizer :func:`supports_threaded_encoding` accepts and a dataset without an indices mapping; a
    worker's failure raises on every rank."""
    process = build_text_batch_processor(
        tokenizer, max_length, text_field=text_field, append_eos=append_eos, truncate=truncate
    )
    cache_file_name = map_cache_file_name(
        "map",
        process,
        dataset,
        desc,
        {"batched": True, "remove_columns": list(dataset.column_names)},
        cache_key_extras={"encoding": "worker threads", "features": TEXT_ROW_FEATURES.to_dict()},
    )
    num_rows = len(dataset)

    def encode(*, num_proc: int | None, load_from_cache_file: bool, cache_file_name: str) -> Dataset:
        names = _part_files(cache_file_name) if load_from_cache_file else None
        if names is None:
            cpus = num_proc or 1
            bulk = find_bulk_encoder(tokenizer)
            workers = 1 if bulk is not None else max(1, min(cpus // THREADS_PER_WORKER, -(-num_rows // BATCH_ROWS)))
            bounds = _bounds_by_text_bytes(dataset.data.column(text_field), workers)
            job = _EncodeJob(dataset, tokenizer, max_length, text_field, append_eos, truncate, bounds, bulk)
            names = _encode_into(job, cache_file_name, workers, max(1, cpus // workers))
        return _load_parts(names)

    return coordinated_dataset_operation(
        encode,
        dataset=dataset,
        operation_name=f"map operation ({desc})",
        num_proc=num_proc,
        cache_file_name=cache_file_name,
    )
