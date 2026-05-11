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

import android.util.Log
import com.google.gson.Gson
import com.google.gson.JsonObject
import java.io.Closeable
import java.io.File

private const val GTAG = "GemmaTokenizer"

/**
 * Pure-Kotlin SentencePiece Unigram tokenizer for EmbeddingGemma.
 *
 * Reads the `tokenizer.json` produced by either:
 *
 *   # Option A – tokenizers library (Unigram list format)
 *   from tokenizers import SentencePieceUnigramTokenizer
 *   t = SentencePieceUnigramTokenizer.from_spm("sentencepiece.model")
 *   t.save("tokenizer.json")
 *
 *   # Option B – transformers library (dict-style vocab)
 *   from transformers import GemmaTokenizerFast
 *   t = GemmaTokenizerFast(vocab_file="sentencepiece.model", legacy=False)
 *   t.save_pretrained(".")  # use the tokenizer.json written here
 *
 * Both formats are detected automatically:
 *   - List format  : `"vocab": [["token", score], ...]`  – Unigram with log-probs
 *   - Object format: `"vocab": {"token": id, ...}`        – BPE/dict style; scores
 *     are synthesised as token-length (longer matches preferred, approximating BPE).
 *
 * `added_tokens` entries (special tokens) are layered on top of the model vocab
 * so that PAD=0 / EOS=1 / BOS=2 / UNK=3 remain at their canonical Gemma positions.
 *
 * Gemma normalisation applied before encoding:
 *   – every space is replaced by "▁"
 *   – "▁" is prepended to the whole string
 */
class GemmaTokenizer(tokenizerJson: File) : Closeable {

  private val scores: FloatArray       // scores[id] = Viterbi weight
  private val vocabMap: HashMap<String, Int>
  private val maxTokenLen: Int
  private val unkId: Int

  init {
    val root = Gson().fromJson(tokenizerJson.readText(), JsonObject::class.java)

    // -----------------------------------------------------------------------
    // 1. Parse the core model vocab
    // -----------------------------------------------------------------------
    val model = root.getAsJsonObject("model")
      ?: throw IllegalArgumentException("tokenizer.json is missing 'model' object")

    val vocabElement = model.get("vocab")
      ?: throw IllegalArgumentException("tokenizer.json model is missing 'vocab'")

    // Temporary mutable map; we'll finalise scores[] after knowing the size.
    val tempMap = HashMap<String, Int>()   // token → id
    val tempScore = HashMap<Int, Float>()  // id   → score

    var maxId = 0

    when {
      vocabElement.isJsonArray -> {
        // ---- Unigram list format: [["token", score], ...] ------------------
        val arr = vocabElement.asJsonArray
        for (i in 0 until arr.size()) {
          val entry = arr[i].asJsonArray
          val token = entry[0].asString
          val score = entry[1].asFloat
          tempMap[token] = i
          tempScore[i] = score
          if (i > maxId) maxId = i
        }
        Log.d(GTAG, "Parsed Unigram list vocab (${arr.size()} entries)")
      }

      vocabElement.isJsonObject -> {
        // ---- Dict format: {"token": id, ...} --------------------------------
        val obj = vocabElement.asJsonObject
        for ((token, idEl) in obj.entrySet()) {
          val id = idEl.asInt
          tempMap[token] = id
          // Use token length as score so the Viterbi prefers fewer, longer tokens.
          tempScore[id] = token.length.toFloat()
          if (id > maxId) maxId = id
        }
        Log.d(GTAG, "Parsed dict-style vocab (${obj.size()} entries)")
      }

      else -> throw IllegalArgumentException(
        "Unexpected vocab type in tokenizer.json: ${vocabElement::class.java.simpleName}"
      )
    }

    // -----------------------------------------------------------------------
    // 2. Overlay added_tokens (special tokens with fixed IDs).
    //    These take priority over whatever may be in the model vocab.
    // -----------------------------------------------------------------------
    root.getAsJsonArray("added_tokens")?.forEach { el ->
      val obj = el.asJsonObject
      val id    = obj.get("id").asInt
      val token = obj.get("content").asString
      tempMap[token] = id
      tempScore[id]  = 0f
      if (id > maxId) maxId = id
    }

    // -----------------------------------------------------------------------
    // 3. Build final arrays
    // -----------------------------------------------------------------------
    scores   = FloatArray(maxId + 1) { tempScore[it] ?: -1e9f }
    vocabMap = tempMap

    var maxLen = 1
    for (token in tempMap.keys) if (token.length > maxLen) maxLen = token.length
    maxTokenLen = maxLen

    // Resolve unk_id: JSON value is an index within the model vocab.
    val rawUnk = model.get("unk_id")?.takeIf { !it.isJsonNull }?.asInt ?: 0
    unkId = tempMap.values.minOrNull()?.let { rawUnk } ?: rawUnk   // clamp to valid range

    Log.d(GTAG, "Ready: vocabSize=${maxId + 1}, maxTokenLen=$maxLen, unkId=$unkId")
  }

  /**
   * Returns SentencePiece token IDs for [text] (no BOS / EOS – callers add those).
   */
  fun encode(text: String): LongArray {
    if (text.isEmpty()) return LongArray(0)

    // Gemma normalisation: prepend ▁, replace spaces with ▁.
    val norm = buildString {
      append('▁')
      for (ch in text) append(if (ch == ' ') '▁' else ch)
    }
    val n = norm.length

    val NEG_INF = Float.NEGATIVE_INFINITY
    val dpScore = FloatArray(n + 1) { NEG_INF }
    val dpPrev  = IntArray(n + 1) { -1 }
    val dpToken = IntArray(n + 1) { unkId }
    dpScore[0]  = 0f

    for (start in 0 until n) {
      val cur = dpScore[start]
      if (cur == NEG_INF) continue

      val limit = minOf(n, start + maxTokenLen)
      for (end in start + 1..limit) {
        val id = vocabMap[norm.substring(start, end)] ?: continue
        val s  = cur + scores[id]
        if (s > dpScore[end]) {
          dpScore[end] = s
          dpPrev[end]  = start
          dpToken[end] = id
        }
      }

      // Advance one char as UNK when no vocab token starts here.
      if (dpScore[start + 1] == NEG_INF) {
        dpScore[start + 1] = cur - 20f
        dpPrev[start + 1]  = start
        dpToken[start + 1] = unkId
      }
    }

    val ids = ArrayDeque<Long>()
    var pos = n
    while (pos > 0) {
      ids.addFirst(dpToken[pos].toLong())
      pos = dpPrev[pos]
    }
    return ids.toLongArray()
  }

  override fun close() {}
}
