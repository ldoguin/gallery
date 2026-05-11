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

import com.google.ai.edge.gallery.ui.common.chat.ChatMessageText

/**
 * A message returned from [ConversationRepository.searchSimilarWithScores], paired with the
 * cosine distance from the query vector (0 = identical, 1 = orthogonal).
 */
data class ScoredMessage(val message: ChatMessageText, val distance: Float)

/**
 * Diagnostic snapshot of the vector store, used for debug UI.
 *
 * @param totalMessages  Total chat_message documents in the collection.
 * @param zeroVectorMessages  Messages whose embedding is an all-zero vector (model wasn't ready).
 * @param sessions  Total session documents.
 * @param embeddingDimensions  Dimension the active embedding model reports.
 */
data class VectorStoreDebugStats(
  val totalMessages: Int,
  val zeroVectorMessages: Int,
  val sessions: Int,
  val embeddingDimensions: Int,
)

/** Persists and retrieves chat messages organized into sessions. */
interface ConversationRepository {

  /** Saves [message] under [modelId] / [sessionId]. */
  fun saveMessage(modelId: String, sessionId: String, message: ChatMessageText)

  /** Returns all messages for [modelId] ordered by timestamp (used for backwards-compat). */
  fun getMessages(modelId: String): List<ChatMessageText>

  /** Deletes all messages (and sessions) associated with [modelId]. */
  fun clearMessages(modelId: String)

  // ---------------------------------------------------------------------------
  // Session API
  // ---------------------------------------------------------------------------

  /** Returns all sessions for [modelId], ordered by creation time descending. */
  fun getSessions(modelId: String): List<ConversationSession>

  /** Returns all messages for a specific [sessionId], ordered by timestamp ascending. */
  fun getMessagesForSession(sessionId: String): List<ChatMessageText>

  /** Deletes the session document and all its messages for [sessionId]. */
  fun deleteSession(sessionId: String)

  // ---------------------------------------------------------------------------
  // Vector search
  // ---------------------------------------------------------------------------

  /**
   * Returns up to [topK] messages whose embeddings are semantically closest to [queryText],
   * ordered by ascending cosine distance (cross-conversation search).
   *
   * Only messages with cosine distance ≤ [maxDistance] are returned.
   * Cosine distance = 1 − cosine_similarity, so maxDistance=0.40 means similarity ≥ 0.60.
   */
  fun searchSimilar(
    queryText: String,
    modelId: String,
    topK: Int = 5,
    maxDistance: Float = 0.40f,
  ): List<ChatMessageText>

  /**
   * Like [searchSimilar] but also returns the cosine distance for each result so callers can
   * display or log relevance scores.
   */
  fun searchSimilarWithScores(
    queryText: String,
    modelId: String,
    topK: Int = 5,
    maxDistance: Float = 0.40f,
  ): List<ScoredMessage>

  /**
   * Brute-force cosine search computed entirely in Kotlin — no IVF index involved.
   * Use this to determine whether similarity=1.0 is an index problem or a data problem:
   * if this also returns 1.0 the stored embeddings are zero; if it returns real values the
   * IVF index is the culprit.
   *
   * Also logs the L2 norm of the query embedding so the caller can verify the model is live.
   */
  fun searchBruteForce(queryText: String, topK: Int = 10): List<ScoredMessage>

  /** Returns a diagnostic snapshot of the vector store for debugging. */
  fun getDebugStats(): VectorStoreDebugStats

  /**
   * Finds every stored message whose embedding is an all-zero vector (saved before the embedding
   * model was ready) and recomputes its embedding using the now-loaded model.
   *
   * @return The number of documents that were updated.
   */
  fun reEmbedZeroVectors(): Int

  /**
   * Recomputes embeddings for ALL stored messages using the currently loaded model.
   * Use this after replacing a broken tokenizer/model to fix stale embeddings that are
   * non-zero but incorrect (e.g. constant vectors produced by an empty-vocab tokenizer).
   *
   * @return The number of documents that were updated.
   */
  fun reEmbedAll(): Int

  /**
   * Clears all stored messages/sessions and rebuilds the vector index for the new [dimensions].
   * Must be called whenever the active embedding model changes.
   */
  fun switchEmbeddingModel(dimensions: Int)
}
