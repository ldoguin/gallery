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

import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * End-to-end tests for the tokenizer + TFLite embedding pipeline.
 *
 * These tests use the locally bundled assets:
 *   app/src/main/assets/embeddings/embeddinggemma-300m-seq256.tflite        (~171 MB)
 *   app/src/main/assets/embeddings/embeddinggemma-300m-seq256.tokenizer.json
 *
 * They are skipped automatically if either file is missing or the tokenizer still has fewer
 * than 1000 vocab entries (old broken version).  Run them after:
 *   1. cp <generated>/tokenizer.json assets/embeddings/embeddinggemma-300m-seq256.tokenizer.json
 *   2. cp embeddinggemma-300M_seq256_mixed-precision.tflite assets/embeddings/embeddinggemma-300m-seq256.tflite
 *
 * TFLite note: The litert dependency bundles Android x86_64 .so files which do not run on
 * the desktop JVM.  These tests therefore use the GemmaTokenizer directly and validate the
 * token sequences; actual TFLite inference is covered by the instrumented tests in androidTest/.
 */
class EmbeddingPipelineTest {

  companion object {
    private val ASSETS_DIR = File("src/main/assets/embeddings")
    private val TFLITE_FILE = File(ASSETS_DIR, "embeddinggemma-300m-seq256.tflite")
    private val TOKENIZER_FILE = File(ASSETS_DIR, "embeddinggemma-300m-seq256.tokenizer.json")

    private const val TASK_PREFIX = "task: semantic similarity | query: "
    private const val MIN_VOCAB_SIZE = 1_000
    private const val MIN_TFLITE_SIZE = 100_000_000L // 100 MB
  }

  // ---------------------------------------------------------------------------
  // Asset existence / integrity checks
  // These run even without a valid tokenizer; they diagnose the setup.
  // ---------------------------------------------------------------------------

  @Test
  fun `tflite asset exists and is large enough to be a real model`() {
    assertTrue(
      "TFLite model not found at ${TFLITE_FILE.absolutePath}.\n" +
        "Run: cp embeddinggemma-300M_seq256_mixed-precision.tflite embeddinggemma-300m-seq256.tflite\n" +
        "inside app/src/main/assets/embeddings/",
      TFLITE_FILE.exists()
    )
    assertTrue(
      "TFLite file is ${TFLITE_FILE.length()} bytes — expected > 100 MB for a real EmbeddingGemma model.\n" +
        "The file may be a stub or a failed download.",
      TFLITE_FILE.length() >= MIN_TFLITE_SIZE
    )
  }

  @Test
  fun `tflite asset has valid FlatBuffer magic bytes`() {
    assumeTrue("TFLite file not found", TFLITE_FILE.exists())
    // A valid .tflite FlatBuffer starts with the root table offset (4 bytes)
    // followed immediately or near the file identifier "TFL3".
    // Minimal check: file is not HTML (server-returned error page) or JSON.
    val header = TFLITE_FILE.inputStream().use { it.readNBytes(16) }
    val headerStr = String(header, Charsets.ISO_8859_1)
    assertFalse(
      "TFLite file starts with '<' — looks like an HTML error page, not a real model.\n" +
        "The download likely failed (auth issue or redirect).",
      headerStr.startsWith("<")
    )
    assertFalse(
      "TFLite file starts with '{' — looks like JSON, not a FlatBuffer.",
      headerStr.startsWith("{")
    )
    assertTrue(
      "TFLite file does not contain the 'TFL3' file identifier in its first 16 bytes.\n" +
        "Header (hex): ${header.joinToString(" ") { "%02x".format(it) }}",
      headerStr.contains("TFL3")
    )
  }

  @Test
  fun `tokenizer asset exists and contains a real vocabulary`() {
    assertTrue(
      "Tokenizer not found at ${TOKENIZER_FILE.absolutePath}.\n" +
        "Copy the generated tokenizer.json here.",
      TOKENIZER_FILE.exists()
    )
    assertTrue(
      "Tokenizer file is ${TOKENIZER_FILE.length()} bytes — expected > 5 MB for a 262k-entry vocab.\n" +
        "The 2.3 KB file with only 5 special tokens is still in place.\n" +
        "Run the Python conversion script and copy the output here.",
      TOKENIZER_FILE.length() > 5_000_000L
    )
  }

  // ---------------------------------------------------------------------------
  // Tokenizer correctness (runs if vocab looks valid)
  // ---------------------------------------------------------------------------

  @Test
  fun `production tokenizer produces distinct tokens for distinct inputs`() {
    assumeTrue("Tokenizer file not found", TOKENIZER_FILE.exists())
    assumeTrue(
      "Tokenizer file too small (old 5-token version)",
      TOKENIZER_FILE.length() > 5_000_000L
    )

    val tok = GemmaTokenizer(TOKENIZER_FILE)

    val pairs = listOf(
      "What is the capital of France?"   to "What is the capital of Germany?",
      "I love machine learning"          to "I hate machine learning",
      "The cat sat on the mat"           to "The dog ran in the park",
      "Hello world"                      to "Goodbye world",
    )

    for ((a, b) in pairs) {
      val idsA = tok.encode("$TASK_PREFIX$a").toList()
      val idsB = tok.encode("$TASK_PREFIX$b").toList()
      assertNotEquals(
        "Identical token sequences for semantically different inputs — all embeddings will be 1.0.\n" +
          "  Input A: \"$a\" → $idsA\n" +
          "  Input B: \"$b\" → $idsB",
        idsA, idsB
      )
    }
  }

  @Test
  fun `production tokenizer does not produce all-UNK sequences`() {
    assumeTrue("Tokenizer file not found", TOKENIZER_FILE.exists())
    assumeTrue("Tokenizer file too small", TOKENIZER_FILE.length() > 5_000_000L)

    val tok = GemmaTokenizer(TOKENIZER_FILE)
    val unkId = 3L

    val sentences = listOf(
      "What is the meaning of life?",
      "The quick brown fox jumps over the lazy dog",
      "machine learning embeddings semantic search",
    )

    for (sentence in sentences) {
      val ids = tok.encode("$TASK_PREFIX$sentence").toList()
      val unkFraction = ids.count { it == unkId }.toFloat() / ids.size
      assertTrue(
        "More than 50% of tokens are UNK for: \"$sentence\"\n" +
          "UNK fraction: ${"%.1f".format(unkFraction * 100)}% — vocab is probably not loaded correctly.\n" +
          "Token IDs (first 20): ${ids.take(20)}",
        unkFraction < 0.5f
      )
    }
  }

  @Test
  fun `task prefix tokenizes to a non-trivial sequence`() {
    assumeTrue("Tokenizer file not found", TOKENIZER_FILE.exists())
    assumeTrue("Tokenizer file too small", TOKENIZER_FILE.length() > 5_000_000L)

    val tok = GemmaTokenizer(TOKENIZER_FILE)
    val prefixIds = tok.encode(TASK_PREFIX).toList()

    // The task prefix is ~8 words; should produce at least 5 tokens.
    assertTrue(
      "Task prefix '$TASK_PREFIX' produced only ${prefixIds.size} tokens — " +
        "tokenizer may not be working. IDs: $prefixIds",
      prefixIds.size >= 5
    )
  }

  @Test
  fun `sequence fits within 256 token budget including BOS and EOS`() {
    assumeTrue("Tokenizer file not found", TOKENIZER_FILE.exists())
    assumeTrue("Tokenizer file too small", TOKENIZER_FILE.length() > 5_000_000L)

    val tok = GemmaTokenizer(TOKENIZER_FILE)
    val seqLen = 256
    val maxContent = seqLen - 2 // BOS + EOS

    val longInput = "$TASK_PREFIX" + "word ".repeat(300)
    val ids = tok.encode(longInput)

    assertTrue(
      "encode() returned ${ids.size} tokens for a 300-word input — " +
        "EmbeddingHelper truncates to $maxContent content tokens, this is fine as long as " +
        "short inputs are not also being truncated.",
      ids.size > maxContent // should be longer than maxContent (gets truncated by EmbeddingHelper)
    )

    val shortInput = "$TASK_PREFIX hello world"
    val shortIds = tok.encode(shortInput)
    assertTrue(
      "Short input \"hello world\" produced ${shortIds.size} tokens — expected fewer than $maxContent",
      shortIds.size < maxContent
    )
  }
}
