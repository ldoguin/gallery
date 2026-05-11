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

import android.content.Context
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.mockito.Mockito.mock
import java.io.File
import java.io.FileOutputStream
import java.nio.file.Files

/**
 * Unit tests for [EmbeddingHelper].
 *
 * These tests cover the failure-resilience paths that do NOT require a real TFLite runtime:
 *
 *  - No model loaded → embed() returns zero vector, isReady=false.
 *  - switchModel() with a missing / too-small file → lastError set, isReady=false.
 *  - switchModel() with a missing tokenizer → lastError set.
 *  - close() resets state.
 *
 * Full end-to-end embedding correctness (non-constant vectors, cosine similarity) is verified
 * in the instrumented tests (androidTest) which run on a real device with the TFLite runtime.
 */
class EmbeddingHelperTest {

  private lateinit var context: Context
  private lateinit var helper: EmbeddingHelper
  private lateinit var tmpDir: File

  @Before
  fun setUp() {
    context = mock(Context::class.java)
    helper = EmbeddingHelper(context)
    tmpDir = Files.createTempDirectory("embedding_test").toFile()
  }

  // ---------------------------------------------------------------------------
  // Default state (no model loaded)
  // ---------------------------------------------------------------------------

  @Test
  fun `isReady is false when no model is loaded`() {
    assertFalse(helper.isReady)
  }

  @Test
  fun `embed returns zero vector when no model is loaded`() {
    val dims = helper.dimensions
    val result = helper.embed("hello world")
    assertEquals("Zero vector must have correct length", dims, result.size)
    assertTrue("All values must be 0.0 when no model is loaded", result.all { it == 0f })
  }

  @Test
  fun `lastError is null before any switchModel call`() {
    assertNull(helper.lastError)
  }

  // ---------------------------------------------------------------------------
  // switchModel with invalid files
  // ---------------------------------------------------------------------------

  @Test
  fun `switchModel sets lastError when model file is too small`() {
    val tiny = File(tmpDir, "tiny.tflite").also { it.writeText("x") }
    helper.switchModel(modelFile = tiny, tokenizerFile = null, dims = 128)

    assertFalse("isReady must be false after loading a too-small model", helper.isReady)
    assertNotNull("lastError must be set when the model file is too small", helper.lastError)
    assertTrue(
      "lastError should mention bytes; got: ${helper.lastError}",
      helper.lastError!!.contains("bytes", ignoreCase = true)
    )
  }

  @Test
  fun `switchModel sets lastError when tokenizer file is missing`() {
    // A realistic-sized fake model file (>10 KB of zeros).
    val fakeModel = File(tmpDir, "model.tflite")
    FileOutputStream(fakeModel).use { it.write(ByteArray(12_000)) }

    val missingTokenizer = File(tmpDir, "does_not_exist.tokenizer.json")

    helper.switchModel(
      modelFile = fakeModel,
      tokenizerFile = missingTokenizer,
      dims = 128,
    )

    assertFalse("isReady must be false when tokenizer is missing", helper.isReady)
    assertNotNull("lastError must be set when tokenizer is missing", helper.lastError)
  }

  @Test
  fun `switchModel sets lastError when tokenizer file exists but is too small`() {
    val fakeModel = File(tmpDir, "model.tflite")
    FileOutputStream(fakeModel).use { it.write(ByteArray(12_000)) }

    val tinyTok = File(tmpDir, "tiny.tokenizer.json").also { it.writeText("{}") }

    helper.switchModel(
      modelFile = fakeModel,
      tokenizerFile = tinyTok,
      dims = 128,
    )

    assertFalse(helper.isReady)
    assertNotNull(helper.lastError)
    assertTrue(
      "lastError should mention 'small' or 'size'; got: ${helper.lastError}",
      helper.lastError!!.contains("small", ignoreCase = true) ||
        helper.lastError!!.contains("size", ignoreCase = true)
    )
  }

  @Test
  fun `embed still returns zero vector after failed switchModel`() {
    val tiny = File(tmpDir, "tiny.tflite").also { it.writeText("x") }
    helper.switchModel(modelFile = tiny, tokenizerFile = null, dims = 64)

    val result = helper.embed("anything")
    assertEquals(64, result.size)
    assertTrue(result.all { it == 0f })
  }

  // ---------------------------------------------------------------------------
  // close()
  // ---------------------------------------------------------------------------

  @Test
  fun `close resets isReady to false and clears lastError`() {
    // Trigger an error to set lastError.
    val tiny = File(tmpDir, "tiny.tflite").also { it.writeText("x") }
    helper.switchModel(modelFile = tiny, tokenizerFile = null, dims = 128)
    assertNotNull(helper.lastError)

    helper.close()

    assertFalse(helper.isReady)
    assertNull("close() should clear lastError", helper.lastError)
  }

  @Test
  fun `calling close on a fresh helper does not throw`() {
    helper.close()
    assertFalse(helper.isReady)
  }

  // ---------------------------------------------------------------------------
  // Regression: zero-vector detection
  // ---------------------------------------------------------------------------

  /**
   * If the embedding model fails to load silently (isReady=false but no crash),
   * embed() must return an all-zero vector — not a partial or random vector.
   * Zero-norm vectors are detected by reEmbedZeroVectors() and re-processed once the model loads.
   */
  @Test
  fun `regression - embed returns all-zero float array when not ready`() {
    assertFalse(helper.isReady)
    val out = helper.embed("the quick brown fox jumps over the lazy dog")
    val norm = out.fold(0.0) { acc, v -> acc + v * v }
    assertEquals(
      "L2 norm of embed() must be 0.0 when no model is loaded (zero vector guard). " +
        "Got norm=$norm for output: ${out.take(5).toList()}...",
      0.0, norm, 1e-9
    )
  }
}
