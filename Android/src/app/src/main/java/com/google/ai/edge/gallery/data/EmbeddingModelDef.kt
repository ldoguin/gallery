/*
 * Copyright 2025 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.ai.edge.gallery.data

/** Metadata for a TFLite sentence-embedding model. */
data class EmbeddingModelDef(
  /** Stable ID used as the filename stem and for persistence. */
  val id: String,
  val displayName: String,
  val description: String,
  /** Public (or gated-but-auth-handled) download URL for the `.tflite` file. */
  val url: String,
  /** Output vector size in floats. Determines the CBL vector index dimension. */
  val dimensions: Int,
  /** Approximate download size in bytes, used for progress display. */
  val sizeInBytes: Long,
  /**
   * Download URL for the HuggingFace tokenizer JSON (`tokenizer.json`).
   * Null when the tokenizer cannot be fetched automatically (e.g. the upstream repo only
   * provides a binary `sentencepiece.model` that must be converted offline first).
   */
  val tokenizerUrl: String? = null,
  /**
   * True when the model requires a `tokenizer.json` file (either downloaded via [tokenizerUrl]
   * or bundled as an asset). When true [EmbeddingHelper] passes tokenized INT32 input; when
   * false the model accepts raw string tensors directly.
   * Defaults to true iff [tokenizerUrl] is set, but can be set independently.
   */
  val requiresTokenizer: Boolean = tokenizerUrl != null,
  /** Fixed input sequence length for tokenized models (must match the `.tflite` filename). */
  val sequenceLength: Int = 256,
  /**
   * Optional task prefix prepended to every text before tokenization.
   * EmbeddingGemma is instruction-tuned; prefixes improve retrieval quality.
   */
  val taskPrefix: String = "",
  /** True if the HuggingFace download requires a Bearer token (gated model). */
  val requiresAuth: Boolean = false,
)

val AVAILABLE_EMBEDDING_MODELS: List<EmbeddingModelDef> = listOf(
  EmbeddingModelDef(
    id = "embeddinggemma-300m-seq256",
    displayName = "EmbeddingGemma 300M",
    // The upstream repo (litert-community/embeddinggemma-300m) ships sentencepiece.model,
    // not tokenizer.json.  Bundle both files in assets/embeddings/ after offline conversion:
    //   pip install tokenizers sentencepiece
    //   python3 -c "from tokenizers import SentencePieceUnigramTokenizer; \
    //     t = SentencePieceUnigramTokenizer.from_spm('sentencepiece.model'); \
    //     t.save('embeddinggemma-300m-seq256.tokenizer.json')"
    description = "Google EmbeddingGemma — 768-dim, multilingual, Gemma 3 backbone. Best quality. Must be bundled as an asset (~179 MB).",
    url = "https://huggingface.co/litert-community/embeddinggemma-300m/resolve/main/embeddinggemma-300M_seq256_mixed-precision.tflite",
    tokenizerUrl = null,          // no downloadable tokenizer.json in the repo
    requiresTokenizer = true,     // must be bundled as embeddinggemma-300m-seq256.tokenizer.json
    dimensions = 768,
    sizeInBytes = 179_000_000L,
    sequenceLength = 256,
    taskPrefix = "task: semantic similarity | query: ",
    requiresAuth = true,
  ),
  EmbeddingModelDef(
    id = "use-english",
    displayName = "USE English",
    description = "Universal Sentence Encoder — fast, English-only, 512-dim. No login required (~6 MB).",
    url = "https://storage.googleapis.com/mediapipe-models/text_embedder/universal_sentence_encoder/float32/1/universal_sentence_encoder.tflite",
    dimensions = 512,
    sizeInBytes = 6_200_000L,
  ),
)

val DEFAULT_EMBEDDING_MODEL: EmbeddingModelDef = AVAILABLE_EMBEDDING_MODELS.first()
