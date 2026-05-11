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
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

private const val TAG = "AGEmbeddingModelRepo"

/**
 * Manages the lifecycle of sentence-embedding models: discovery, download, selection,
 * and hot-swapping.
 *
 * Coordinates [EmbeddingHelper] (runtime) and [ConversationRepository] (storage) so that
 * switching a model atomically updates both the embedder and the vector index.
 */
class EmbeddingModelRepository(
  private val context: Context,
  private val embeddingHelper: EmbeddingHelper,
  private val conversationRepository: ConversationRepository,
  private val dataStoreRepository: DataStoreRepository,
) {

  private val _selectedModel = MutableStateFlow(resolveSavedModel())
  val selectedModel: StateFlow<EmbeddingModelDef> = _selectedModel.asStateFlow()

  private val _isEmbeddingReady = MutableStateFlow(embeddingHelper.isReady)
  val isEmbeddingReadyFlow: StateFlow<Boolean> = _isEmbeddingReady.asStateFlow()
  val isEmbeddingReady: Boolean get() = embeddingHelper.isReady

  private val _loadError = MutableStateFlow<String?>(null)
  val loadError: StateFlow<String?> = _loadError.asStateFlow()

  fun isSelectedModelDownloaded(): Boolean = isDownloaded(_selectedModel.value)

  /** Delegates directly to [EmbeddingHelper.embed] for debug probing. */
  fun embed(text: String): FloatArray = embeddingHelper.embed(text)

  private val _downloadProgress = MutableStateFlow<Map<String, Float>>(emptyMap())
  val downloadProgress: StateFlow<Map<String, Float>> = _downloadProgress.asStateFlow()

  private val _switchEvents = MutableSharedFlow<EmbeddingModelDef>()
  val switchEvents: SharedFlow<EmbeddingModelDef> = _switchEvents.asSharedFlow()

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  fun modelFile(model: EmbeddingModelDef): File =
    File(context.filesDir, "embeddings/${model.id}.tflite")

  fun tokenizerFile(model: EmbeddingModelDef): File =
    File(context.filesDir, "embeddings/${model.id}.tokenizer.json")

  /**
   * A model is considered downloaded only when all required files are on disk.
   */
  fun isDownloaded(model: EmbeddingModelDef): Boolean {
    if (!modelFile(model).exists()) return false
    if (model.requiresTokenizer && !tokenizerFile(model).exists()) return false
    return true
  }

  fun delete(model: EmbeddingModelDef) {
    modelFile(model).takeIf { it.exists() }?.delete()
    tokenizerFile(model).takeIf { it.exists() }?.delete()
    Log.i(TAG, "Deleted ${model.displayName}")
    if (model.id == _selectedModel.value.id && embeddingHelper.isReady) {
      embeddingHelper.close()
      _isEmbeddingReady.value = false
      _loadError.value = null
    }
  }

  suspend fun switchTo(model: EmbeddingModelDef) = withContext(Dispatchers.IO) {
    if (!isDownloaded(model)) download(model)
    val file = modelFile(model)
    if (!file.exists()) {
      Log.e(TAG, "Cannot switch — model file missing after download attempt")
      return@withContext
    }
    loadModel(model)
    conversationRepository.switchEmbeddingModel(model.dimensions)
    dataStoreRepository.saveSelectedEmbeddingModelId(model.id)
    _selectedModel.value = model
    _switchEvents.emit(model)
    Log.i(TAG, "Switched to ${model.displayName}")
  }

  suspend fun initializeWithSavedModel() = withContext(Dispatchers.IO) {
    val model = _selectedModel.value
    // Always call download() — for asset-backed files (tokenizer) it overwrites the cached copy
    // with the bundled APK version, so a regenerated tokenizer.json takes effect immediately
    // without requiring the user to clear app data.  For network files (.tflite) download() is
    // a no-op when the file already exists on disk.
    download(model)
    if (isDownloaded(model)) {
      loadModel(model)
      Log.i(TAG, "Initialized with ${model.displayName}")
      // Fix any messages that were saved before the model was ready (zero vectors).
      val fixed = conversationRepository.reEmbedZeroVectors()
      if (fixed > 0) Log.i(TAG, "Re-embedded $fixed zero-vector messages")
    }
  }

  /**
   * Downloads the model `.tflite` and (if required) the tokenizer JSON.
   * Progress is reported as 0→1 over the combined byte count of all files.
   */
  suspend fun download(model: EmbeddingModelDef) = withContext(Dispatchers.IO) {
    val modelDest = modelFile(model)
    modelDest.parentFile?.mkdirs()
    val tokenizerDest = if (model.requiresTokenizer) tokenizerFile(model) else null

    // For each file, prefer a bundled asset over a network download.
    val needModelDownload = !modelDest.exists() &&
      !copyAssetToFile("embeddings/${model.id}.tflite", modelDest)
    // Asset-backed tokenizers are always refreshed from the APK so that regenerated
    // tokenizer.json files (e.g. after fixing a broken vocab) take effect without
    // requiring users to clear app data.
    val needTokenizerDownload = if (tokenizerDest != null) {
      !copyAssetToFile("embeddings/${model.id}.tokenizer.json", tokenizerDest) &&
        !tokenizerDest.exists()
    } else false

    if (!needModelDownload && !needTokenizerDownload) {
      Log.i(TAG, "All files for ${model.displayName} ready (from assets or disk)")
      if (model.id == _selectedModel.value.id && !embeddingHelper.isReady) {
        loadModel(model)
        Log.i(TAG, "Auto-loaded ${model.displayName}")
      }
      return@withContext
    }

    val authToken = if (model.requiresAuth)
      dataStoreRepository.readAccessTokenData()?.accessToken
    else null

    if (needTokenizerDownload && model.tokenizerUrl == null) {
      // Tokenizer is required but has no download URL and was not found in assets.
      Log.e(TAG, "Tokenizer for ${model.displayName} must be bundled as an asset — see EmbeddingModelDef for instructions.")
      _downloadProgress.value = _downloadProgress.value - model.id
      return@withContext
    }

    // Estimate total bytes for combined progress (only count files still to download).
    val tokenizerSize = if (needTokenizerDownload) 5_000_000L else 0L
    val totalBytes = (if (needModelDownload) model.sizeInBytes else 0L) + tokenizerSize

    _downloadProgress.value = _downloadProgress.value + (model.id to 0f)
    try {
      var byteOffset = 0L

      // 1. Download the model binary if not already on disk.
      if (needModelDownload) {
        val modelTmp = File(modelDest.parent, "${modelDest.name}.tmp")
        downloadToFile(
          url = model.url,
          totalBytes = totalBytes,
          byteOffset = byteOffset,
          dest = modelTmp,
          authToken = authToken,
        ) { progress -> _downloadProgress.value = _downloadProgress.value + (model.id to progress) }
        modelTmp.renameTo(modelDest)
        byteOffset += model.sizeInBytes
        Log.i(TAG, "Downloaded model for ${model.displayName} (${modelDest.length() / 1024} KB)")
      }

      // 2. Download the tokenizer JSON if needed (and URL is available).
      if (needTokenizerDownload && tokenizerDest != null && model.tokenizerUrl != null) {
        val tokTmp = File(tokenizerDest.parent, "${tokenizerDest.name}.tmp")
        downloadToFile(
          url = model.tokenizerUrl,
          totalBytes = totalBytes,
          byteOffset = byteOffset,
          dest = tokTmp,
          authToken = authToken,
        ) { progress -> _downloadProgress.value = _downloadProgress.value + (model.id to progress) }
        tokTmp.renameTo(tokenizerDest)
        Log.i(TAG, "Downloaded tokenizer for ${model.displayName}")
      }

      // Auto-load if this is the selected model and the embedder isn't ready yet.
      if (model.id == _selectedModel.value.id && !embeddingHelper.isReady) {
        loadModel(model)
        Log.i(TAG, "Auto-loaded ${model.displayName} after download")
      }
    } catch (e: Exception) {
      Log.e(TAG, "Failed to download ${model.displayName}", e)
      File(modelDest.parent, "${modelDest.name}.tmp").delete()
      if (tokenizerDest != null) File(tokenizerDest.parent, "${tokenizerDest.name}.tmp").delete()
    } finally {
      _downloadProgress.value = _downloadProgress.value - model.id
    }
  }

  // ---------------------------------------------------------------------------
  // Helpers
  // ---------------------------------------------------------------------------

  private fun loadModel(model: EmbeddingModelDef) {
    val tokFile = if (model.requiresTokenizer) tokenizerFile(model) else null
    embeddingHelper.switchModel(
      modelFile = modelFile(model),
      tokenizerFile = tokFile,
      dims = model.dimensions,
      seqLen = model.sequenceLength,
      prefix = model.taskPrefix,
    )
    _isEmbeddingReady.value = embeddingHelper.isReady
    _loadError.value = embeddingHelper.lastError
  }

  /**
   * Attempts to copy a single bundled asset to [dest].
   * Returns true if the asset exists in the APK and was copied (or [dest] already existed).
   * Returns false if the asset is not bundled.
   */
  private fun copyAssetToFile(assetPath: String, dest: File): Boolean {
    return try {
      context.assets.open(assetPath).use { input ->
        dest.parentFile?.mkdirs()
        input.copyTo(dest.outputStream())
      }
      Log.d(TAG, "Copied asset $assetPath → ${dest.path}")
      true
    } catch (_: Exception) {
      false
    }
  }

  private fun resolveSavedModel(): EmbeddingModelDef {
    val savedId = dataStoreRepository.readSelectedEmbeddingModelId()
    return AVAILABLE_EMBEDDING_MODELS.find { it.id == savedId } ?: DEFAULT_EMBEDDING_MODEL
  }

  /**
   * Downloads [url] to [dest], reporting combined progress across multiple files.
   *
   * @param totalBytes   Grand total bytes for all files being downloaded (for combined progress).
   * @param byteOffset   Bytes already received before this file started (for combined progress).
   * @param authToken    Bearer token for gated HuggingFace models, or null.
   */
  private fun downloadToFile(
    url: String,
    totalBytes: Long,
    byteOffset: Long,
    dest: File,
    authToken: String?,
    onProgress: (Float) -> Unit,
  ) {
    var currentUrl = url
    repeat(10) {
      val conn = URL(currentUrl).openConnection() as HttpURLConnection
      conn.instanceFollowRedirects = false
      conn.setRequestProperty("Accept", "application/octet-stream, */*;q=0.9")
      conn.setRequestProperty("User-Agent", "okhttp/4.9.3")
      if (authToken != null) conn.setRequestProperty("Authorization", "Bearer $authToken")
      conn.connect()
      val code = conn.responseCode
      when {
        code in 300..399 -> {
          currentUrl = conn.getHeaderField("Location") ?: return
          conn.disconnect()
        }
        code == 200 -> {
          val contentType = conn.contentType ?: ""
          if (contentType.startsWith("text/html")) {
            conn.disconnect()
            error("Server returned HTML for $currentUrl — URL may be invalid or login required.")
          }
          var bytesReceived = 0L
          conn.inputStream.use { input ->
            FileOutputStream(dest).use { output ->
              val buf = ByteArray(65_536)
              var read: Int
              while (input.read(buf).also { read = it } != -1) {
                output.write(buf, 0, read)
                bytesReceived += read
                if (totalBytes > 0)
                  onProgress((byteOffset + bytesReceived).toFloat() / totalBytes)
              }
            }
          }
          conn.disconnect()
          return
        }
        else -> {
          conn.disconnect()
          error("HTTP $code for $currentUrl")
        }
      }
    }
    error("Too many redirects for $url")
  }
}
