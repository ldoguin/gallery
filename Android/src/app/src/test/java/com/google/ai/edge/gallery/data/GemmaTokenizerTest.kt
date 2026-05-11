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

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Unit tests for [GemmaTokenizer].
 *
 * These tests use small synthetic tokenizer.json fixtures stored in src/test/resources/.
 * They are critical for diagnosing the "all similarities = 1.0" bug: if the tokenizer produces
 * identical token sequences for all inputs the embedding model outputs a constant vector.
 *
 * Two fixture formats are tested (both must produce non-constant, input-dependent token IDs):
 *  - tokenizer_unigram.json  → list format `"vocab": [["token", score], ...]`
 *  - tokenizer_dict.json     → dict format `"vocab": {"token": id, ...}`
 */
class GemmaTokenizerTest {

  // ---------------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------------

  private fun tokenizerFile(resourceName: String): File {
    val url = GemmaTokenizerTest::class.java.classLoader!!.getResource(resourceName)
      ?: error("Test resource not found: $resourceName")
    return File(url.toURI())
  }

  // ---------------------------------------------------------------------------
  // Unigram (list) format
  // ---------------------------------------------------------------------------

  @Test
  fun `unigram - empty input returns empty array`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    assertEquals(0, tok.encode("").size)
  }

  @Test
  fun `unigram - known word produces non-empty token sequence`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    val ids = tok.encode("cat")
    assertTrue("Expected at least one token for 'cat'", ids.isNotEmpty())
  }

  @Test
  fun `unigram - different words produce different token IDs`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    val catIds = tok.encode("cat").toList()
    val dogIds = tok.encode("dog").toList()
    assertNotEquals(
      "encode('cat') and encode('dog') must differ — identical sequences mean the " +
        "vocab is not being loaded and all tokens are falling back to UNK.",
      catIds, dogIds
    )
  }

  @Test
  fun `unigram - different sentences produce different token IDs`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    val ids1 = tok.encode("the cat sat on the mat").toList()
    val ids2 = tok.encode("the dog sat on the mat").toList()
    assertNotEquals(
      "Sentences that differ only by one word must produce different token sequences.",
      ids1, ids2
    )
  }

  @Test
  fun `unigram - vocab words are recognized without falling through to UNK everywhere`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    // "the cat" normalises to "▁the▁cat"; both are in the test vocab.
    // Viterbi should prefer the multi-char tokens → exactly 2 tokens expected.
    val ids = tok.encode("the cat")
    // Allow for some UNK fallback at boundaries, but not every single char being UNK.
    assertTrue(
      "Expected a compact tokenisation (≤ 4 tokens) for 'the cat' which contains " +
        "exactly the vocab entries '▁the' and '▁cat'. Got ${ids.size} tokens: ${ids.toList()}",
      ids.size <= 4
    )
  }

  @Test
  fun `unigram - BOS and EOS are NOT prepended or appended by the tokenizer`() {
    // BOS=2, EOS=1 are caller's responsibility (EmbeddingHelper adds them).
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    val ids = tok.encode("the cat")
    assertFalse("BOS (id=2) must not appear in encode() output", 2L in ids.toList())
    assertFalse("EOS (id=1) must not appear in encode() output", 1L in ids.toList())
  }

  @Test
  fun `unigram - same input always produces the same token IDs`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    val first  = tok.encode("the cat sat on the mat").toList()
    val second = tok.encode("the cat sat on the mat").toList()
    assertEquals("Tokenisation must be deterministic.", first, second)
  }

  @Test
  fun `unigram - space is treated as word boundary (Gemma normalisation)`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_unigram.json"))
    // "cat" normalises to "▁cat" (whole-word token).
    // "thecat" normalises to "▁thecat" (no such token → falls back to char-level).
    val catIds    = tok.encode("cat").toList()
    val thecatIds = tok.encode("thecat").toList()
    // At minimum the first token ID should differ.
    assertNotEquals("Space-separated vs concatenated words must tokenise differently.", catIds, thecatIds)
  }

  // ---------------------------------------------------------------------------
  // Dict (object) format
  // ---------------------------------------------------------------------------

  @Test
  fun `dict - empty input returns empty array`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_dict.json"))
    assertEquals(0, tok.encode("").size)
  }

  @Test
  fun `dict - known word produces non-empty token sequence`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_dict.json"))
    assertTrue(tok.encode("cat").isNotEmpty())
  }

  @Test
  fun `dict - different words produce different token IDs`() {
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_dict.json"))
    val catIds = tok.encode("cat").toList()
    val dogIds = tok.encode("dog").toList()
    assertNotEquals(
      "encode('cat') and encode('dog') must differ in dict-format tokenizer.",
      catIds, dogIds
    )
  }

  @Test
  fun `dict - same words in both formats resolve to in-vocab tokens`() {
    // Dict format uses token-length scores; '▁cat' (length 4) beats single chars.
    val tok = GemmaTokenizer(tokenizerFile("tokenizer_dict.json"))
    val ids = tok.encode("cat")
    // Expect just one token whose value matches the dict entry for "▁cat" (id=6).
    assertEquals("'cat' should tokenise to a single '▁cat' token (id=6) in dict format.", 1, ids.size)
    assertEquals(6L, ids[0])
  }

  // ---------------------------------------------------------------------------
  // Regression: detects the "constant UNK" failure mode
  // ---------------------------------------------------------------------------

  /**
   * This test directly exposes the root-cause bug when all similarities equal 1.0:
   * if the tokenizer cannot find ANY vocab entry the Viterbi path degrades entirely
   * to UNK tokens, producing an identical token sequence for every input string.
   *
   * Both formats are checked by the tests above, but this test makes the failure
   * mode explicit so it shows up with a clear message in the test report.
   */
  @Test
  fun `regression - tokenizer is not producing constant UNK-only sequences`() {
    for (resourceName in listOf("tokenizer_unigram.json", "tokenizer_dict.json")) {
      val tok = GemmaTokenizer(tokenizerFile(resourceName))
      val unkId = 3L  // fixed by added_tokens in both fixtures

      val catIds = tok.encode("cat").toList()
      val dogIds = tok.encode("dog").toList()

      assertFalse(
        "$resourceName: 'cat' tokenised to all-UNK ($catIds) — vocab is not being parsed correctly.",
        catIds.all { it == unkId }
      )
      assertFalse(
        "$resourceName: 'dog' tokenised to all-UNK ($dogIds) — vocab is not being parsed correctly.",
        dogIds.all { it == unkId }
      )
      assertNotEquals(
        "$resourceName: 'cat' and 'dog' produce identical token sequences ($catIds) — " +
          "embedding model will output a constant vector for all inputs, causing all " +
          "cosine similarities to be 1.0.",
        catIds, dogIds
      )
    }
  }

  // ---------------------------------------------------------------------------
  // Production tokenizer.json diagnostics
  // ---------------------------------------------------------------------------

  /**
   * Validates that the production tokenizer.json bundled with the app contains a real vocabulary,
   * not just the 5 special tokens.
   *
   * ROOT CAUSE of "all similarities = 1.0":
   *   The transformers library's GemmaTokenizerFast.save_pretrained() writes a tokenizer.json
   *   whose "vocab" only contains the special tokens (<pad>=0, <eos>=1, <bos>=2, <unk>=3,
   *   <mask>=4) with "merges": []. The full SentencePiece vocabulary is stored separately in
   *   sentencepiece.model, which GemmaTokenizer does not read. Every word therefore falls back
   *   to UNK → identical token sequence for all inputs → constant TFLite output → cosine
   *   distance = 0 → similarity = 1.0 for every pair.
   *
   * FIX: regenerate tokenizer.json using the tokenizers library (Unigram list format):
   *   from tokenizers import SentencePieceUnigramTokenizer
   *   t = SentencePieceUnigramTokenizer.from_spm("sentencepiece.model")
   *   t.save("tokenizer.json")
   *
   * The resulting file embeds the full vocab as a list of [token, score] pairs, which
   * GemmaTokenizer's list-format branch reads correctly.
   */
  @Test
  fun `production tokenizer json vocab contains more than just special tokens`() {
    val file = tokenizerFile("tokenizer.json")
    val tok = GemmaTokenizer(file)

    // The production file has "vocab": {"<pad>":0,...,"<mask>":4} with only 5 entries.
    // A correct Gemma tokenizer embeds ~256k tokens.
    // We only need to confirm it's far more than 5.
    val catIds = tok.encode("cat").toList()
    val dogIds = tok.encode("dog").toList()
    val unkId = 3L

    assertFalse(
      "PRODUCTION BUG: tokenizer.json encodes 'cat' as all-UNK $catIds.\n" +
        "The 'model.vocab' in tokenizer.json contains only special tokens — the SentencePiece\n" +
        "vocabulary was not embedded. Regenerate tokenizer.json with:\n" +
        "  from tokenizers import SentencePieceUnigramTokenizer\n" +
        "  t = SentencePieceUnigramTokenizer.from_spm(\"sentencepiece.model\")\n" +
        "  t.save(\"tokenizer.json\")\n" +
        "then copy it to app/src/main/assets/embeddings/<model-id>.tokenizer.json",
      catIds.all { it == unkId }
    )

    assertNotEquals(
      "PRODUCTION BUG: 'cat' and 'dog' tokenise identically ($catIds).\n" +
        "This causes the TFLite model to produce a constant embedding vector for all inputs,\n" +
        "which makes every cosine similarity equal 1.0.",
      catIds, dogIds
    )
  }

  /**
   * The sentencepiece.model asset must be a real model file (> 1 MB).
   * A file smaller than 1 MB indicates it was never downloaded or is a stub.
   * Note: GemmaTokenizer does not read sentencepiece.model — this test is informational only,
   * confirming whether the model file exists for offline regeneration of tokenizer.json.
   */
  @Test
  fun `sentencepiece model file is a realistic size`() {
    val file = tokenizerFile("sentencepiece.model")
    assertTrue(
      "sentencepiece.model is only ${file.length()} bytes — expected > 1 MB for a real Gemma " +
        "SentencePiece model. This file is only needed to regenerate tokenizer.json; the app " +
        "itself only reads tokenizer.json.",
      file.length() > 1_000_000L
    )
  }
}
