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
import com.couchbase.lite.Collection
import com.couchbase.lite.Database
import com.couchbase.lite.MutableArray
import com.couchbase.lite.MutableDocument
import com.couchbase.lite.Parameters
import com.couchbase.lite.VectorIndexConfiguration
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageText
import com.google.ai.edge.gallery.ui.common.chat.ChatSide

private const val TAG = "AGConversationRepo"
private const val DOC_TYPE = "chat_message"
private const val SESSION_DOC_TYPE = "chat_session"
private const val VECTOR_INDEX_NAME = "chat_vector_idx"

/**
 * Couchbase Lite 4.0 implementation of [ConversationRepository].
 *
 * Messages are stored as `chat_message` documents with a `sessionId` field.
 * A lightweight `chat_session` document (keyed as `session-<uuid>`) is created the first time a
 * USER message is saved in a new session, storing the session title and creation time.
 *
 * [initialDimensions] must match the output dimension of the embedding model active when the DB
 * was last opened.  Call [switchEmbeddingModel] with the new dimension whenever the active model
 * changes — this clears all stored messages/sessions and recreates the vector index.
 */
class CouchbaseLiteConversationRepository(
  private val database: Database,
  private val embeddingHelper: EmbeddingHelper,
  initialDimensions: Int,
) : ConversationRepository {

  private val collection: Collection = database.defaultCollection!!

  init {
    try {
      createVectorIndex(initialDimensions)
      Log.d(TAG, "Vector index ready (${initialDimensions}-dim)")
    } catch (e: Exception) {
      Log.w(TAG, "Vector index setup skipped: ${e.message}")
    }
  }

  // ---------------------------------------------------------------------------
  // ConversationRepository
  // ---------------------------------------------------------------------------

  override fun saveMessage(modelId: String, sessionId: String, message: ChatMessageText) {
    try {
      val embedding = embeddingHelper.embed(message.content)
      val norm = embedding.fold(0.0) { acc, v -> acc + v * v }.let { Math.sqrt(it) }
      Log.d(TAG, "saveMessage: embNorm=%.4f modelReady=${embeddingHelper.isReady} content='${message.content.take(40)}'".format(norm))
      val embeddingArray = MutableArray()
      embedding.forEach { embeddingArray.addFloat(it) }

      val doc = MutableDocument()
      doc.setString("type", DOC_TYPE)
      doc.setString("modelId", modelId)
      doc.setString("sessionId", sessionId)
      doc.setString("side", message.side.name)
      doc.setString("content", message.content)
      doc.setLong("timestamp", System.currentTimeMillis())
      doc.setFloat("latencyMs", message.latencyMs)
      doc.setString("accelerator", message.accelerator)
      doc.setBoolean("isMarkdown", message.isMarkdown)
      doc.setBoolean("hideSenderLabel", message.hideSenderLabel)
      doc.setArray("embedding", embeddingArray)
      collection.save(doc)

      // Create session metadata document on the first USER message of a session.
      if (message.side == ChatSide.USER) {
        ensureSessionDocument(modelId, sessionId, message.content)
      }
    } catch (e: Exception) {
      Log.e(TAG, "Failed to save message", e)
    }
  }

  override fun getMessages(modelId: String): List<ChatMessageText> {
    return try {
      val query = database.createQuery(
        "SELECT * FROM _ " +
          "WHERE type = '$DOC_TYPE' AND modelId = \$modelId " +
          "ORDER BY timestamp ASC"
      )
      query.parameters = Parameters().apply { setString("modelId", modelId) }

      val results = mutableListOf<ChatMessageText>()
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val dict = result.getDictionary("_") ?: return@forEach
          results.add(docToMessage(dict))
        }
      }
      results
    } catch (e: Exception) {
      Log.e(TAG, "Failed to get messages for '$modelId'", e)
      emptyList()
    }
  }

  override fun clearMessages(modelId: String) {
    try {
      val msgQuery = database.createQuery(
        "SELECT META().id AS docId FROM _ " +
          "WHERE type = '$DOC_TYPE' AND modelId = \$modelId"
      )
      msgQuery.parameters = Parameters().apply { setString("modelId", modelId) }
      deleteByQuery(msgQuery)

      val sessionQuery = database.createQuery(
        "SELECT META().id AS docId FROM _ " +
          "WHERE type = '$SESSION_DOC_TYPE' AND modelId = \$modelId"
      )
      sessionQuery.parameters = Parameters().apply { setString("modelId", modelId) }
      deleteByQuery(sessionQuery)
    } catch (e: Exception) {
      Log.e(TAG, "Failed to clear messages for '$modelId'", e)
    }
  }

  // ---------------------------------------------------------------------------
  // Session API
  // ---------------------------------------------------------------------------

  override fun getSessions(modelId: String): List<ConversationSession> {
    return try {
      val query = database.createQuery(
        "SELECT * FROM _ " +
          "WHERE type = '$SESSION_DOC_TYPE' AND modelId = \$modelId " +
          "ORDER BY createdAt DESC"
      )
      query.parameters = Parameters().apply { setString("modelId", modelId) }

      val results = mutableListOf<ConversationSession>()
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val dict = result.getDictionary("_") ?: return@forEach
          val sessionId = dict.getString("sessionId") ?: return@forEach
          results.add(
            ConversationSession(
              sessionId = sessionId,
              modelId = modelId,
              title = dict.getString("title") ?: "",
              createdAt = dict.getLong("createdAt"),
            )
          )
        }
      }
      results
    } catch (e: Exception) {
      Log.e(TAG, "Failed to get sessions for '$modelId'", e)
      emptyList()
    }
  }

  override fun getMessagesForSession(sessionId: String): List<ChatMessageText> {
    return try {
      val query = database.createQuery(
        "SELECT * FROM _ " +
          "WHERE type = '$DOC_TYPE' AND sessionId = \$sessionId " +
          "ORDER BY timestamp ASC"
      )
      query.parameters = Parameters().apply { setString("sessionId", sessionId) }

      val results = mutableListOf<ChatMessageText>()
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val dict = result.getDictionary("_") ?: return@forEach
          results.add(docToMessage(dict))
        }
      }
      results
    } catch (e: Exception) {
      Log.e(TAG, "Failed to get messages for session '$sessionId'", e)
      emptyList()
    }
  }

  override fun deleteSession(sessionId: String) {
    try {
      // Delete session metadata document
      collection.getDocument("session-$sessionId")?.let { collection.delete(it) }

      // Delete all messages for this session
      val query = database.createQuery(
        "SELECT META().id AS docId FROM _ " +
          "WHERE type = '$DOC_TYPE' AND sessionId = \$sessionId"
      )
      query.parameters = Parameters().apply { setString("sessionId", sessionId) }
      deleteByQuery(query)
    } catch (e: Exception) {
      Log.e(TAG, "Failed to delete session '$sessionId'", e)
    }
  }

  // ---------------------------------------------------------------------------
  // Vector search
  // ---------------------------------------------------------------------------

  override fun searchSimilar(
    queryText: String,
    modelId: String,
    topK: Int,
    maxDistance: Float,
  ): List<ChatMessageText> {
    return try {
      val embedding = embeddingHelper.embed(queryText)
      val vectorArray = MutableArray()
      embedding.forEach { vectorArray.addFloat(it) }

      val distFn = "APPROX_VECTOR_DISTANCE(embedding, \$queryVector, 'cosine')"
      val query = database.createQuery(
        "SELECT *, $distFn AS distance " +
          "FROM _ " +
          "WHERE type = '$DOC_TYPE' AND $distFn <= \$maxDistance " +
          "ORDER BY $distFn ASC " +
          "LIMIT \$topK"
      )
      query.parameters = Parameters().apply {
        setArray("queryVector", vectorArray)
        setValue("topK", topK)
        setFloat("maxDistance", maxDistance)
      }

      val results = mutableListOf<ChatMessageText>()
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val dict = result.getDictionary("_") ?: return@forEach
          results.add(docToMessage(dict))
        }
      }
      results
    } catch (e: Exception) {
      Log.e(TAG, "Failed to search messages for '$modelId'", e)
      emptyList()
    }
  }

  override fun searchSimilarWithScores(
    queryText: String,
    modelId: String,
    topK: Int,
    maxDistance: Float,
  ): List<ScoredMessage> {
    return try {
      val embedding = embeddingHelper.embed(queryText)
      val vectorArray = MutableArray()
      embedding.forEach { vectorArray.addFloat(it) }

      val distFn = "APPROX_VECTOR_DISTANCE(embedding, \$queryVector, 'cosine')"
      val query = database.createQuery(
        "SELECT *, $distFn AS distance " +
          "FROM _ " +
          "WHERE type = '$DOC_TYPE' AND $distFn <= \$maxDistance " +
          "ORDER BY $distFn ASC " +
          "LIMIT \$topK"
      )
      query.parameters = Parameters().apply {
        setArray("queryVector", vectorArray)
        setValue("topK", topK)
        setFloat("maxDistance", maxDistance)
      }

      val results = mutableListOf<ScoredMessage>()
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val dict = result.getDictionary("_") ?: return@forEach
          val distance = result.getFloat("distance")
          results.add(ScoredMessage(docToMessage(dict), distance))
        }
      }
      results
    } catch (e: Exception) {
      Log.e(TAG, "Failed to search messages with scores for '$modelId'", e)
      emptyList()
    }
  }

  override fun getDebugStats(): VectorStoreDebugStats {
    return try {
      val totalQuery = database.createQuery(
        "SELECT COUNT(*) AS cnt FROM _ WHERE type = '$DOC_TYPE'"
      )
      val total = totalQuery.execute().use { rs ->
        rs.allResults().firstOrNull()?.getInt("cnt") ?: 0
      }

      val sessionQuery = database.createQuery(
        "SELECT COUNT(*) AS cnt FROM _ WHERE type = '$SESSION_DOC_TYPE'"
      )
      val sessions = sessionQuery.execute().use { rs ->
        rs.allResults().firstOrNull()?.getInt("cnt") ?: 0
      }

      // Count messages whose embedding is an all-zero vector.
      // We detect this by checking if the L2 norm of the embedding is exactly 0.
      // Couchbase N1QL doesn't have a SUM-over-array function, so we fetch embeddings
      // in batches and check in Kotlin. We limit to 500 docs to keep it fast for debug.
      val embQuery = database.createQuery(
        "SELECT embedding FROM _ WHERE type = '$DOC_TYPE' LIMIT 500"
      )
      var zeroCount = 0
      embQuery.execute().use { rs ->
        rs.allResults().forEach { result ->
          val arr = result.getArray("embedding") ?: return@forEach
          var normSq = 0.0
          for (i in 0 until arr.count()) normSq += arr.getFloat(i).toDouble() * arr.getFloat(i).toDouble()
          if (normSq == 0.0) zeroCount++
        }
      }

      VectorStoreDebugStats(
        totalMessages = total,
        zeroVectorMessages = zeroCount,
        sessions = sessions,
        embeddingDimensions = embeddingHelper.dimensions,
      )
    } catch (e: Exception) {
      Log.e(TAG, "Failed to get debug stats", e)
      VectorStoreDebugStats(0, 0, 0, embeddingHelper.dimensions)
    }
  }

  override fun searchBruteForce(queryText: String, topK: Int): List<ScoredMessage> {
    return try {
      val queryEmb = embeddingHelper.embed(queryText)
      val queryNorm = Math.sqrt(queryEmb.fold(0.0) { a, v -> a + v * v })
      Log.d(TAG, "searchBruteForce: queryNorm=%.4f modelReady=${embeddingHelper.isReady}".format(queryNorm))

      // Fetch all messages with their embeddings (cap at 2000).
      val query = database.createQuery(
        "SELECT META().id AS docId, content, side, embedding FROM _ " +
          "WHERE type = '$DOC_TYPE' LIMIT 2000"
      )

      data class Row(val message: ChatMessageText, val emb: FloatArray)
      val rows = mutableListOf<Row>()
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val content = result.getString("content") ?: return@forEach
          val side = runCatching {
            ChatSide.valueOf(result.getString("side") ?: "")
          }.getOrDefault(ChatSide.USER)
          val arr = result.getArray("embedding") ?: return@forEach
          val emb = FloatArray(arr.count()) { arr.getFloat(it) }
          rows.add(Row(ChatMessageText(content = content, side = side), emb))
        }
      }
      Log.d(TAG, "searchBruteForce: scanning ${rows.size} docs")

      // Compute cosine similarity in Kotlin — no index involved.
      val scored = rows.mapNotNull { row ->
        val docNorm = Math.sqrt(row.emb.fold(0.0) { a, v -> a + v * v })
        if (queryNorm == 0.0 || docNorm == 0.0) {
          Log.d(TAG, "searchBruteForce: ZERO norm — query=$queryNorm doc=$docNorm content='${row.message.content.take(30)}'")
          null // skip degenerate vectors
        } else {
          val dot = queryEmb.zip(row.emb).fold(0.0) { a, (q, d) -> a + q * d }
          val cosineSim = dot / (queryNorm * docNorm)
          val distance = (1.0 - cosineSim).toFloat().coerceIn(0f, 2f)
          ScoredMessage(row.message, distance)
        }
      }
      .sortedBy { it.distance }
      .take(topK)

      Log.d(TAG, "searchBruteForce: returned ${scored.size} results (top sim=${scored.firstOrNull()?.let { "%.3f".format(1f - it.distance) } ?: "n/a"})")
      scored
    } catch (e: Exception) {
      Log.e(TAG, "searchBruteForce failed", e)
      emptyList()
    }
  }

  override fun reEmbedZeroVectors(): Int {
    var updated = 0
    try {
      // Fetch id + content + embedding for all chat_message docs (cap at 2000 to stay safe).
      val query = database.createQuery(
        "SELECT META().id AS docId, content, embedding FROM _ " +
          "WHERE type = '$DOC_TYPE' LIMIT 2000"
      )
      val toUpdate = mutableListOf<Pair<String, String>>() // docId → content
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val docId = result.getString("docId") ?: return@forEach
          val content = result.getString("content") ?: return@forEach
          val arr = result.getArray("embedding") ?: return@forEach
          var normSq = 0.0
          for (i in 0 until arr.count()) {
            val v = arr.getFloat(i).toDouble()
            normSq += v * v
          }
          if (normSq == 0.0) toUpdate.add(docId to content)
        }
      }
      Log.d(TAG, "reEmbedZeroVectors: found ${toUpdate.size} zero-vector docs")

      for ((docId, content) in toUpdate) {
        val doc = collection.getDocument(docId)?.toMutable() ?: continue
        val embedding = embeddingHelper.embed(content)
        // Skip if the model is still returning zeros (not yet ready).
        if (embedding.all { it == 0f }) continue
        val embeddingArray = MutableArray()
        embedding.forEach { embeddingArray.addFloat(it) }
        doc.setArray("embedding", embeddingArray)
        collection.save(doc)
        updated++
      }
      Log.d(TAG, "reEmbedZeroVectors: updated $updated docs")
    } catch (e: Exception) {
      Log.e(TAG, "reEmbedZeroVectors failed", e)
    }
    return updated
  }

  override fun reEmbedAll(): Int {
    var updated = 0
    try {
      val query = database.createQuery(
        "SELECT META().id AS docId, content FROM _ " +
          "WHERE type = '$DOC_TYPE' LIMIT 2000"
      )
      val rows = mutableListOf<Pair<String, String>>() // docId → content
      query.execute().use { rs ->
        rs.allResults().forEach { result ->
          val docId = result.getString("docId") ?: return@forEach
          val content = result.getString("content") ?: return@forEach
          rows.add(docId to content)
        }
      }
      Log.d(TAG, "reEmbedAll: re-embedding ${rows.size} docs")

      for ((docId, content) in rows) {
        val doc = collection.getDocument(docId)?.toMutable() ?: continue
        val embedding = embeddingHelper.embed(content)
        if (embedding.all { it == 0f }) continue // model not ready
        val embeddingArray = MutableArray()
        embedding.forEach { embeddingArray.addFloat(it) }
        doc.setArray("embedding", embeddingArray)
        collection.save(doc)
        updated++
      }
      Log.d(TAG, "reEmbedAll: updated $updated docs")
    } catch (e: Exception) {
      Log.e(TAG, "reEmbedAll failed", e)
    }
    return updated
  }

  override fun switchEmbeddingModel(dimensions: Int) {
    try {
      // Delete all chat messages
      val msgQuery = database.createQuery(
        "SELECT META().id AS docId FROM _ WHERE type = '$DOC_TYPE'"
      )
      deleteByQuery(msgQuery)

      // Delete all session documents
      val sessionQuery = database.createQuery(
        "SELECT META().id AS docId FROM _ WHERE type = '$SESSION_DOC_TYPE'"
      )
      deleteByQuery(sessionQuery)

      // Rebuild vector index with the new dimension
      collection.deleteIndex(VECTOR_INDEX_NAME)
      createVectorIndex(dimensions)
      Log.d(TAG, "Switched vector index to ${dimensions}-dim")
    } catch (e: Exception) {
      Log.e(TAG, "Failed to switch embedding model", e)
    }
  }

  // ---------------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------------

  private fun ensureSessionDocument(modelId: String, sessionId: String, firstUserMessage: String) {
    val docId = "session-$sessionId"
    if (collection.getDocument(docId) == null) {
      val doc = MutableDocument(docId)
      doc.setString("type", SESSION_DOC_TYPE)
      doc.setString("sessionId", sessionId)
      doc.setString("modelId", modelId)
      doc.setString("title", firstUserMessage.take(80).trim())
      doc.setLong("createdAt", System.currentTimeMillis())
      collection.save(doc)
      Log.d(TAG, "Created session document: $docId")
    }
  }

  private fun createVectorIndex(dimensions: Int) {
    // centroids=2 is the minimum that still uses the IVF index; works with as few as 2 vectors.
    // numProbes=2 (== centroids) makes the search exhaustive across both clusters, so vectors
    // from any conversation are always reachable — otherwise IVF only searches 1 cluster and
    // silently misses documents that landed in the other cluster.
    val config = VectorIndexConfiguration("embedding", dimensions.toLong(), 2L)
    config.metric = VectorIndexConfiguration.DistanceMetric.COSINE
    config.numProbes = 2L
    collection.createIndex(VECTOR_INDEX_NAME, config)
  }

  private fun deleteByQuery(query: com.couchbase.lite.Query) {
    query.execute().use { rs ->
      rs.allResults().forEach { result ->
        val docId = result.getString("docId") ?: return@forEach
        val doc = collection.getDocument(docId) ?: return@forEach
        collection.delete(doc)
      }
    }
  }

  private fun docToMessage(dict: com.couchbase.lite.Dictionary): ChatMessageText =
    ChatMessageText(
      content = dict.getString("content") ?: "",
      side = runCatching { ChatSide.valueOf(dict.getString("side") ?: "") }
        .getOrDefault(ChatSide.USER),
      latencyMs = dict.getFloat("latencyMs"),
      accelerator = dict.getString("accelerator") ?: "",
      isMarkdown = dict.getBoolean("isMarkdown"),
      hideSenderLabel = dict.getBoolean("hideSenderLabel"),
    )
}
