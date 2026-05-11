# Couchbase Lite RAG

Every LLM chat message (user and assistant) is now persisted to a local Couchbase Lite 4.0 database
and embedded with an on-device sentence embedding model.  Before each user prompt is sent to the
LLM, a semantic search retrieves the most relevant past messages across all sessions and prepends
them as context — Retrieval-Augmented Generation (RAG) running entirely on-device, no cloud required.

## Embedding Model Assets (RAG feature)

The RAG (chat history semantic search) feature requires two binary files that are **not committed
to git** and must be set up manually once per development environment.

Target directory: `app/src/main/assets/embeddings/`

### 1. Download the TFLite model

The model is gated — accept the license on HuggingFace first, then download:

```bash
# Requires: pip install huggingface_hub
python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='litert-community/embeddinggemma-300m',
    filename='embeddinggemma-300M_seq256_mixed-precision.tflite',
    local_dir='app/src/main/assets/embeddings/',
)
"
# Rename to the ID the app expects:
mv app/src/main/assets/embeddings/embeddinggemma-300M_seq256_mixed-precision.tflite \
   app/src/main/assets/embeddings/embeddinggemma-300m-seq256.tflite
```

Alternatively download manually from:
https://huggingface.co/litert-community/embeddinggemma-300m/blob/main/embeddinggemma-300M_seq256_mixed-precision.tflite

### 2. Generate the tokenizer

The HuggingFace repo ships `sentencepiece.model`, not a `tokenizer.json` in the format
`GemmaTokenizer` requires.  Convert it once with the `sentencepiece` Python library:

```bash
pip install sentencepiece huggingface_hub

python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='litert-community/embeddinggemma-300m',
    filename='sentencepiece.model',
    local_dir='/tmp/embeddinggemma/',
)
"

python3 - <<'EOF'
import sentencepiece as spm, json

sp = spm.SentencePieceProcessor()
sp.Load('/tmp/embeddinggemma/sentencepiece.model')

vocab = [[sp.id_to_piece(i), sp.get_score(i)] for i in range(sp.get_piece_size())]
out = {
    'model': {'vocab': vocab, 'unk_id': sp.unk_id()},
    'added_tokens': [
        {'id': sp.pad_id(), 'content': sp.id_to_piece(sp.pad_id())},
        {'id': sp.eos_id(), 'content': sp.id_to_piece(sp.eos_id())},
        {'id': sp.bos_id(), 'content': sp.id_to_piece(sp.bos_id())},
        {'id': sp.unk_id(), 'content': sp.id_to_piece(sp.unk_id())},
    ],
}
with open('app/src/main/assets/embeddings/embeddinggemma-300m-seq256.tokenizer.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False)
print(f"Wrote {len(vocab)} vocab entries")
EOF
```

Expected output: `Wrote 262144 vocab entries`.  A correct tokenizer.json is ~11 MB.

### 3. Verify setup

Run the unit tests — they check both files and skip automatically if either is missing:

```bash
./gradlew testDebugUnitTest --tests="com.google.ai.edge.gallery.data.EmbeddingPipelineTest"
```

All 7 tests should pass (none skipped) once both files are in place.

### Why these files are not committed

- `embeddinggemma-300m-seq256.tflite` — 171 MB, exceeds git's recommended file size limit.
- `embeddinggemma-300m-seq256.tokenizer.json` — ~11 MB generated artifact; regenerate from
  `sentencepiece.model` whenever the upstream model changes.

Both are covered by the `app/src/main/assets/embeddings/` entry in `.gitignore`.

## Quick start: USE English (no setup required)

If you want RAG working immediately without the EmbeddingGemma asset setup, switch to
**USE English** in the app (brain icon → "USE English" → Activate).  It requires no tokenizer,
no HuggingFace account, and downloads automatically (~6 MB).  Quality is lower than EmbeddingGemma
but it is English-only and much easier to get running.

EmbeddingGemma is the default because it is multilingual and produces higher-quality embeddings,
but USE English is a reliable fallback for development and testing.

---

## Data flow

```
User types message
        │
        ▼
  LlmChatViewModel.augmentInput()
        │
        ├─► EmbeddingHelper.embed(query)           ← TFLite inference
        │         │
        │         ▼
        │   CouchbaseLite APPROX_VECTOR_DISTANCE    ← IVF cosine index
        │         │
        │         ▼
        │   top-5 similar past messages
        │         │
        │         ▼
        │   "Relevant prior conversation:\n…"
        │         │
        ├─────────┘  (prepended to user input)
        │
        ▼
  LLM inference  (augmented prompt)
        │
        ▼
  Agent reply streamed to UI
        │
        ▼
  onResponseComplete()
        │
        ├─► conversationRepository.saveMessage()
        │         │
        │         └─► EmbeddingHelper.embed(reply)  ← stored with message
        │
        └─► sessions list refreshed
```

On every `saveMessage` call `EmbeddingHelper.embed()` is called on the IO thread.  If the model
is not yet loaded it returns a zero vector; `reEmbedZeroVectors()` (called automatically after the
model loads) fixes those documents in the background.

---

## IVF index design

The Couchbase vector index uses:
- **metric**: cosine
- **centroids**: 2
- **numProbes**: 2 (= centroids, making the search exhaustive)

`centroids=2` is the minimum the extension accepts and works correctly with as few as 2 stored
vectors.  With the default `numProbes=1`, IVF only searches one cluster and silently misses all
messages in the other — setting `numProbes = centroids` makes the search exhaustive and guarantees
all messages are reachable regardless of how many conversations are stored.

---

## Troubleshooting

### All similarity scores are 1.0

**Symptom**: brute-force search (debug panel) returns `sim 1.000` for every stored message,
regardless of query.

**Causes and fixes** (in order of likelihood):

| Cause | Diagnosis | Fix |
|---|---|---|
| `tokenizer.json` in assets has only 5 vocab entries (5-token stub) | `tokenizer.json` is < 5 KB | Re-generate from `sentencepiece.model` (step 2 above) and copy to assets |
| Correct `tokenizer.json` generated but not copied to assets (`app/src/main/assets/embeddings/`) | File in assets is still 2.3 KB | Copy the generated file (check the path and filename exactly) |
| Old broken tokenizer cached in `filesDir` | Works after clearing app data but not after reinstall | Fixed: `initializeWithSavedModel()` now always calls `download()` which overwrites the cached file from the APK asset |
| Stored embeddings computed with the broken tokenizer (constant non-zero vectors) | `reEmbedZeroVectors()` has no effect | Tap "Re-embed ALL N messages" in the debug panel after fixing the tokenizer |
| Wrong `.tflite` filename in assets | `lastError` contains "too small" or model never loads | Rename to `embeddinggemma-300m-seq256.tflite` |

Run `EmbeddingPipelineTest` — the `production tokenizer json vocab contains more than just special
tokens` test will fail with a clear message if the tokenizer is still broken.

### Embedding model never loads / `isReady` stays false

Check `loadError` in the debug panel (search sheet → expand debug section). Common causes:
- Model file < 10 KB: download failed or wrong file was placed in assets.
- Tokenizer file < 100 bytes: stub file in assets.
- TFLite `Interpreter` threw on init: dimension mismatch or corrupt model file.

### History messages re-saved as duplicates on every launch

**Fixed**: `isLoadingHistory` must be set to `false` *after* the `history.forEach { addMessage() }`
loop, not before it.  If the guard is cleared before messages are replayed, `onMessageAdded`
re-persists each one to the DB.

### IVF search returns no results even though brute-force finds matches

`numProbes` was defaulting to 1 with `centroids=2`, causing half the messages to be unreachable.
Fixed by setting `config.numProbes = 2L` explicitly in `createVectorIndex()`.

---

## Embedding Model API

- `ConversationRepository` / `CouchbaseLiteConversationRepository` — persists chat_message and
  chat_session documents; maintains an IVF cosine vector index (Couchbase vector-search extension)
  on the `embedding` field.
- `ConversationSession` — lightweight session metadata (title, timestamp).

- `EmbeddingModelDef` / `EmbeddingModelRepository` — defines available sentence-embedding models
  (EmbeddingGemma 300 M and USE English), manages download from HuggingFace or from bundled APK
  assets, and hot-swaps models at runtime.
- `EmbeddingHelper` — wraps the TFLite `Interpreter`; supports both tokenized INT32 input
  (EmbeddingGemma) and raw string-tensor input(USE). Returns zero vectors gracefully when the model
  is not yet loaded.
- `GemmaTokenizer` — pure-Kotlin Viterbi SentencePiece tokenizer; reads the `tokenizer.json`
  produced by the `tokenizers` Python library from the model's `sentencepiece.model`.  Supports both
  list (Unigram) and dict (BPE) vocab formats.

- `augmentInput()` — before every user message, embeds the query, queries the vector index for the
  top-5 closest past messages (configurable cosine-distance threshold `RAG_MAX_DISTANCE`), and
  prepends them as "Relevant prior conversation:" context.
- `isLoadingHistory` guard — prevents history replay from re-persisting messages already in the DB.

- `ConversationHistoryPanel` — slide-in panel listing all sessions; tap to resume any past
  conversation.
- `ConversationSearchSheet` — modal search over all stored messages with similarity scores;
  collapsible debug panel shows DB stats, a zero-vector re-embedder, a brute-force cosine search,
  and an embedding-model probe.
- `EmbeddingModelBottomSheet` — lets users switch the embedding model (EmbeddingGemma ↔ USE English) 
  and activate/deactivate it.
- App-bar gains history and search icons; RAG toggle added to chat bar.
- `RAG_MAX_DISTANCE` slider added to the model configuration view alongside temperature, topK, etc.

- `settings.proto` gains `selected_embedding_model_id` (field 11).
- `DataStoreRepository` gains `saveSelectedEmbeddingModelId` / `readSelectedEmbeddingModelId`.

- `GemmaTokenizerTest` — 16 JVM tests covering both vocab formats, Gemma normalisation, UNK fallback
   detection, and a production-tokenizer diagnostic that fails loudly if the bundled tokenizer.json
   has an empty vocab (root cause of the "all similarities = 1.0" bug).
- `EmbeddingHelperTest` — 9 JVM tests for the no-model-loaded failure paths, invalid-file handling,
   and the zero-vector contract.
- `EmbeddingPipelineTest` — asset-integrity and tokenizer-correctness tests that skip automatically 
   when the bundled model files are absent.

