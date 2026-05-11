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
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.File

private const val TAG = "AGEmbeddingHelper"

// Special token IDs for the Gemma tokenizer.
private const val BOS_ID = 2
private const val EOS_ID = 1
private const val PAD_ID = 0

/**
 * Wraps the TFLite [Interpreter] for sentence embedding, supporting two input modes:
 *
 * - **Tokenized** (e.g. EmbeddingGemma): requires a [HuggingFaceTokenizer] JSON file.
 *   Prepends BOS (2), appends EOS (1), right-pads with PAD (0) to [sequenceLength].
 *   Passes `[1, sequenceLength]` INT32 tensor; reads `[1, dimensions]` FLOAT32 output.
 *
 * - **String tensor** (e.g. USE): passes `[["text"]]` directly; reads `[1, dimensions]` FLOAT32.
 *
 * Call [switchModel] to hot-swap models at runtime.  [embed] is thread-safe and returns a
 * zero vector when no model is loaded.
 */
class EmbeddingHelper(private val context: Context) {

  @Volatile private var interpreter: Interpreter? = null
  @Volatile private var tokenizer: GemmaTokenizer? = null
  @Volatile private var usesTokenizer: Boolean = false

  @Volatile var dimensions: Int = DEFAULT_EMBEDDING_MODEL.dimensions
    private set
  @Volatile var sequenceLength: Int = DEFAULT_EMBEDDING_MODEL.sequenceLength
    private set
  @Volatile var taskPrefix: String = DEFAULT_EMBEDDING_MODEL.taskPrefix
    private set

  /** Human-readable description of the last load failure, or null on success. */
  @Volatile var lastError: String? = null
    private set

  /**
   * True once both the interpreter (and tokenizer if required) are loaded.
   */
  val isReady: Boolean
    get() = interpreter != null && (!usesTokenizer || tokenizer != null)

  /**
   * Loads a new model, replacing any previously loaded one.
   *
   * @param modelFile    The `.tflite` file.
   * @param tokenizerFile  The HuggingFace tokenizer JSON, or null for string-input models.
   * @param dims         Output embedding dimension.
   * @param seqLen       Fixed input sequence length (tokenized models only).
   * @param prefix       Task prefix prepended before tokenization.
   */
  @Synchronized
  fun switchModel(
    modelFile: File,
    tokenizerFile: File?,
    dims: Int,
    seqLen: Int = 256,
    prefix: String = "",
  ) {
    lastError = null
    interpreter?.close()
    interpreter = null
    tokenizer?.close()
    tokenizer = null
    usesTokenizer = tokenizerFile != null

    if (modelFile.length() < 10_000L) {
      lastError = "Model file is too small (${modelFile.length()} bytes) — download may have failed."
      Log.e(TAG, lastError!!)
      dimensions = dims
      return
    }

    if (tokenizerFile != null) {
      if (!tokenizerFile.exists() || tokenizerFile.length() < 100L) {
        lastError = "Tokenizer file missing or too small — re-download the model."
        Log.e(TAG, lastError!!)
        dimensions = dims
        return
      }
      tokenizer = try {
        GemmaTokenizer(tokenizerFile)
      } catch (e: Throwable) {
        lastError = "Tokenizer load failed: ${e.javaClass.simpleName}: ${e.message}"
        Log.e(TAG, "Failed to load tokenizer from ${tokenizerFile.path}", e)
        dimensions = dims
        return
      }
    }

    interpreter = try {
      Interpreter(modelFile)
    } catch (e: Throwable) {
      lastError = "${e.javaClass.simpleName}: ${e.message}"
      Log.e(TAG, "Failed to load model from ${modelFile.path}", e)
      tokenizer?.close()
      tokenizer = null
      null
    }

    dimensions = dims
    sequenceLength = seqLen
    taskPrefix = prefix
    Log.d(TAG, "Switched to ${modelFile.name} (${dims}-dim, tokenized=$usesTokenizer), ready=$isReady")
  }

  /**
   * Returns a [dimensions]-element embedding for [text].
   * Returns a zero vector if no model is loaded.
   */
  @Synchronized
  fun embed(text: String): FloatArray {
    val interp = interpreter ?: return FloatArray(dimensions)
    return if (usesTokenizer) embedTokenized(interp, text) else embedString(interp, text)
  }

  @Synchronized
  fun close() {
    interpreter?.close()
    interpreter = null
    tokenizer?.close()
    tokenizer = null
    lastError = null
  }

  // ---------------------------------------------------------------------------
  // Private helpers
  // ---------------------------------------------------------------------------

  private fun embedTokenized(interp: Interpreter, text: String): FloatArray {
    val tok = tokenizer ?: return FloatArray(dimensions)
    return try {
      val prefixed = if (taskPrefix.isNotEmpty()) "$taskPrefix$text" else text
      val ids: LongArray = tok.encode(prefixed)

      // BOS + content (truncated) + EOS + right-pad with PAD
      val maxContent = sequenceLength - 2
      val input = IntArray(sequenceLength) { PAD_ID }
      input[0] = BOS_ID
      val contentLen = minOf(ids.size, maxContent)
      for (i in 0 until contentLen) input[i + 1] = ids[i].toInt()
      input[contentLen + 1] = EOS_ID

      val batchedInput = Array(1) { input }          // [1, seqLen] INT32
      val output = Array(1) { FloatArray(dimensions) } // [1, dims] FLOAT32
      val outputs = HashMap<Int, Any>().also { it[0] = output }
      interp.runForMultipleInputsOutputs(arrayOf<Any>(batchedInput), outputs)
      output[0]
    } catch (e: Exception) {
      Log.e(TAG, "Tokenized embed failed", e)
      FloatArray(dimensions)
    }
  }

  private fun embedString(interp: Interpreter, text: String): FloatArray {
    return try {
      val output = Array(1) { FloatArray(dimensions) }
      val outputs = HashMap<Int, Any>().also { it[0] = output }
      interp.runForMultipleInputsOutputs(arrayOf<Any>(arrayOf(text)), outputs)
      output[0]
    } catch (e: Exception) {
      Log.e(TAG, "String embed failed", e)
      FloatArray(dimensions)
    }
  }
}
