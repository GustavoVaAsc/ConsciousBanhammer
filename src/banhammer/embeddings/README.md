# embeddings

`embeddings` turns texts into vectors with one shared LaBSE model and finds nearest neighbours
between those vectors. Two pipeline steps use it: translation duplicates among messages (D13,
D14) and candidate pairs among rule items for the rule graph (D14, D15). Both steps need the
same model and the same search, so the code lives in one place.

It sits one layer above `core`. It imports only `core`, which the import-linter `layers`
contract in `pyproject.toml` enforces. The pipeline subpackages (`rules`, `messages`, and so on)
import it through its public exports, and they sit above it. The top layer, `stages` (the DVC
entry points), wires both to `params.yaml`.

## Contents

- [Modules](#modules)
- [Data flow](#data-flow)
- [Configuration](#configuration)
- [Design notes](#design-notes)
- [Running the tests](#running-the-tests)
- [Safety notes](#safety-notes)
- [See also](#see-also)

## Modules

| Module | Public names | Purpose |
|---|---|---|
| `protocol.py` | `Embedder` | Protocol with one method, `encode(texts) -> float32 array`. Lets the pipeline swap in a test double (`tests/embedder_double.py`). |
| `sentence_transformer_embedder.py` | `SentenceTransformerEmbedder` | The real `Embedder`. Loads a LaBSE snapshot offline onto a device the caller passes in. `from_hub` downloads the pinned snapshot first. |
| `neighbours.py` | `ExactNeighbourSearch`, `NeighbourPairs` | Exact top-k search by dot product over unit vectors, in chunks of query rows. `between` searches one matrix against another, and `within` searches a matrix against itself. |
| `settings.py` | `EmbedderSettings` | The `embedder` section of `params.yaml`: model id, pinned commit, batch size and sequence length. |
| `constants.py` | `EMBEDDER_SECTION`, `EMBEDDING_MATRIX_NDIM`, `UNIT_NORM_TOLERANCE` | Fixed facts: the section name and the checks on matrix shape and norm. |
| `errors.py` | `NeighbourSearchError`, `EmbeddingError` | Raised for bad matrices or parameters, and for a model that does not report its output size. |

`embeddings/__init__.py` re-exports the names above. `SentenceTransformerEmbedder` is loaded on
first access, so importing the package does not import `sentence_transformers`.

## Data flow

Texts go in, pairs come out. The consumer decides what a pair means.

```mermaid
flowchart LR
    texts["texts (str list)"] --> embedder["SentenceTransformerEmbedder.encode<br/>LaBSE, batch_size, normalized"]
    embedder --> vectors["float32 matrix<br/>one unit row per text"]
    vectors --> search{"ExactNeighbourSearch"}
    search -->|"between(queries, corpus)"| pairs["NeighbourPairs<br/>query_indices, corpus_indices, scores"]
    search -->|"within(embeddings)"| pairs
    pairs --> edges["NeighbourPairs.edges()<br/>list of (row, row) int tuples"]
    edges --> consumer["consumer, for example UnionFind.union_all"]
```

The steps in order:

1. `SentenceTransformerEmbedder.encode` embeds the texts with normalization on, so each row has
   norm 1.
2. `ExactNeighbourSearch.between` compares query rows with corpus rows. `within` compares rows
   with other rows of the same matrix and never returns a row as its own neighbour.
3. Each search keeps the `k` best corpus rows per query row. It drops scores below `min_score`
   when that is set.
4. `NeighbourPairs.edges()` returns plain `int` tuples, in the order of the result. These tuples
   go straight into `UnionFind.union_all` (see `core/union_find.py`), which rejects NumPy
   integers.

Pairs are ordered by query row, then by descending score, then by ascending corpus row
(`neighbours.py`, `_ordered`).

## Configuration

The model settings come from the `embedder` section of `params.yaml`. The search settings come
from the section of the stage that calls the search.

| Key | Type | Read by | Notes |
|---|---|---|---|
| `embedder.model` | string | `EmbedderSettings` | Hugging Face repo id, `sentence-transformers/LaBSE` in `params.yaml`. |
| `embedder.revision` | 40-character lowercase commit hash | `EmbedderSettings` | Pinned, so the weights cannot move. A branch or tag fails validation. |
| `embedder.batch_size` | integer, greater than 0 | `SentenceTransformerEmbedder.encode` | Passed to `sentence-transformers`. |
| `embedder.max_seq_length` | integer, greater than 0 | `SentenceTransformerEmbedder.__init__` | Maximum tokens per text. |
| `rules.neighbours_k`, `rules.neighbours_chunk_size`, `rules.neighbours_min_cosine` | integer, integer, float | `stages/rules_candidates.py` | Rule candidate search: `k`, `chunk_size`, `min_score`. |
| `messages.dedup.k`, `messages.dedup.chunk_size`, `messages.dedup.candidate_floor` | integer, integer, float | `messages/pool_builder.py` (run by `stages/messages_build.py`) | Translation-duplicate search: `k`, `chunk_size`, `min_score`. |

`ExactNeighbourSearch` takes `device` as an argument. Callers pass a `torch.device`, so the code
runs on the Pi (CPU) and on the GPU box without edits (AGENTS.md H16).

## Design notes

- **Exact search, not an index.** `ExactNeighbourSearch` multiplies query chunks by the full
  corpus. Memory is `chunk_size` times the corpus size, plus the two matrices. The class has no
  approximate index, which keeps the results reproducible (D13).
- **Unit vectors, so dot product is cosine.** Inputs must be float32, finite, and L2-normalized to
  within `UNIT_NORM_TOLERANCE` (`constants.py`). The search rejects anything else with
  `NeighbourSearchError`.
- **Ties at the `k`-th place can differ.** When several corpus rows score exactly the same, the
  backend decides which one fills the last place, and CPU and GPU can disagree. Exact duplicates
  must be removed by hashing before the search, not by relying on `k` (see the docstring of
  `ExactNeighbourSearch`).
- **Empty input is an empty result.** `encode([])` returns a `(0, dimension)` array. If the model
  does not report its dimension, that raises `EmbeddingError`.

## Running the tests

| Machine | Command |
|---|---|
| Any machine, no GPU, no network | `uv run pytest -m "not gpu and not integration" tests/embeddings` |
| GPU box, inside the `work` container | `docker compose --profile train run --rm work uv run pytest -m "not integration" tests/embeddings` |
| Real LaBSE download (only when asked) | `uv run pytest -m integration tests/embeddings` |

The `gpu` marker is used by `tests/embeddings/test_neighbours.py`. The `integration` marker is
used by `tests/embeddings/test_embedding_integration.py`, which downloads LaBSE at the pinned
revision. The unit tests use `tests/embedder_double.py` and a monkeypatched download, so they
make no network calls.

## Safety notes

- **Only the pinned revision loads.** `SentenceTransformerEmbedder.from_hub` calls
  `download_snapshot` from `core` (see [core](../core/README.md)). That path requires a full commit
  hash and allows only safetensors, JSON and text files.
- **The loader is offline and strict.** The model loads from the local snapshot with
  `local_files_only=True`, `trust_remote_code=False` and `use_safetensors=True`
  (`sentence_transformer_embedder.py`). No code from the model repository runs.
- **Every snapshot is checked.** `__init__` calls `verify_snapshot` on the directory before
  loading, so a pickle placed in a local directory fails before the model is read (H16).
- **No secrets are read.** The embedder takes no credentials.

## See also

- [core](../core/README.md): the shared settings reader, the snapshot download and the union-find that consumes the edges.
- [AGENTS.md](../../../AGENTS.md): the layering rules (H16) and the test markers (H13).
- [Architecture decisions](../../../docs/reviews/architecture/doc.md): D13 (translation duplicates), D14 (LaBSE for duplicates and rule candidates), D15 (rule graph edges).
