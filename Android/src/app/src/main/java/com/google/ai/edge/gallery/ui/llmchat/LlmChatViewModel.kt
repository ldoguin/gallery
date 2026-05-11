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

package com.google.ai.edge.gallery.ui.llmchat

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import androidx.lifecycle.viewModelScope
import com.google.ai.edge.gallery.data.ConfigKeys
import com.google.ai.edge.gallery.data.DEFAULT_RAG_MAX_DISTANCE
import com.google.ai.edge.gallery.data.ConversationRepository
import com.google.ai.edge.gallery.data.ConversationSession
import com.google.ai.edge.gallery.data.EmbeddingModelRepository
import com.google.ai.edge.gallery.data.Model
import com.google.ai.edge.gallery.data.ScoredMessage
import com.google.ai.edge.gallery.data.VectorStoreDebugStats
import com.google.ai.edge.gallery.data.Task
import com.google.ai.edge.gallery.runtime.runtimeHelper
import com.google.ai.edge.gallery.ui.common.chat.ChatMessage
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageAudioClip
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageError
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageLoading
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageText
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageThinking
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageType
import com.google.ai.edge.gallery.ui.common.chat.ChatMessageWarning
import com.google.ai.edge.gallery.ui.common.chat.ChatSide
import com.google.ai.edge.gallery.ui.common.chat.ChatViewModel
import com.google.ai.edge.gallery.ui.modelmanager.ModelManagerViewModel
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ToolProvider
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import java.util.UUID
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val TAG = "AGLlmChatViewModel"

@OptIn(ExperimentalApi::class)
open class LlmChatViewModelBase() : ChatViewModel() {

  /** Override to load persisted history for [model] (called once per model per ViewModel life). */
  open fun loadHistory(model: Model) {}

  /** Override to react after a full AGENT response is complete. */
  open fun onResponseComplete(model: Model) {}

  /** Override to react after a session reset clears all messages. */
  open fun onSessionReset(model: Model) {}

  /**
   * Override to augment the raw user [input] before it is sent to the LLM.
   * The default implementation is a no-op.
   */
  open suspend fun augmentInput(model: Model, input: String): String = input

  fun generateResponse(
    model: Model,
    input: String,
    images: List<Bitmap> = listOf(),
    audioMessages: List<ChatMessageAudioClip> = listOf(),
    onFirstToken: (Model) -> Unit = {},
    onDone: () -> Unit = {},
    onError: (String) -> Unit,
    allowThinking: Boolean = false,
  ) {
    val accelerator = model.getStringConfigValue(key = ConfigKeys.ACCELERATOR, defaultValue = "")
    viewModelScope.launch(Dispatchers.Default) {
      setInProgress(true)
      setPreparing(true)

      // Loading.
      addMessage(model = model, message = ChatMessageLoading(accelerator = accelerator))

      // Wait for instance to be initialized.
      while (model.instance == null) {
        delay(100)
      }
      delay(500)

      // Run inference.
      val audioClips: MutableList<ByteArray> = mutableListOf()
      for (audioMessage in audioMessages) {
        audioClips.add(audioMessage.genByteArrayForWav())
      }

      var firstRun = true
      val start = System.currentTimeMillis()

      try {
        val resultListener: (String, Boolean, String?) -> Unit =
          { partialResult, done, partialThinkingResult ->
            if (partialResult.startsWith("<ctrl")) {
              // Do nothing. Ignore control tokens.
            } else {
              // Remove the last message if it is a "loading" message.
              // This will only be done once.
              val lastMessage = getLastMessage(model = model)
              val wasLoading = lastMessage?.type == ChatMessageType.LOADING
              if (wasLoading) {
                removeLastMessage(model = model)
              }

              val thinkingText = partialThinkingResult
              val isThinking = thinkingText != null && thinkingText.isNotEmpty()
              var currentLastMessage = getLastMessage(model = model)

              // If thinking is enabled, add a thinking message.
              if (isThinking) {
                if (currentLastMessage?.type != ChatMessageType.THINKING) {
                  addMessage(
                    model = model,
                    message =
                      ChatMessageThinking(
                        content = "",
                        inProgress = true,
                        side = ChatSide.AGENT,
                        accelerator = accelerator,
                        hideSenderLabel =
                          currentLastMessage?.type == ChatMessageType.COLLAPSABLE_PROGRESS_PANEL,
                      ),
                  )
                }
                updateLastThinkingMessageContentIncrementally(
                  model = model,
                  partialContent = thinkingText!!,
                )
              } else {
                if (currentLastMessage?.type == ChatMessageType.THINKING) {
                  val thinkingMsg = currentLastMessage as ChatMessageThinking
                  if (thinkingMsg.inProgress) {
                    replaceLastMessage(
                      model = model,
                      message =
                        ChatMessageThinking(
                          content = thinkingMsg.content,
                          inProgress = false,
                          side = thinkingMsg.side,
                          accelerator = thinkingMsg.accelerator,
                          hideSenderLabel = thinkingMsg.hideSenderLabel,
                        ),
                      type = ChatMessageType.THINKING,
                    )
                  }
                }
                currentLastMessage = getLastMessage(model = model)
                if (
                  currentLastMessage?.type != ChatMessageType.TEXT ||
                    currentLastMessage.side != ChatSide.AGENT
                ) {
                  // Add an empty message that will receive streaming results.
                  addMessage(
                    model = model,
                    message =
                      ChatMessageText(
                        content = "",
                        side = ChatSide.AGENT,
                        accelerator = accelerator,
                        hideSenderLabel =
                          currentLastMessage?.type == ChatMessageType.COLLAPSABLE_PROGRESS_PANEL ||
                            currentLastMessage?.type == ChatMessageType.THINKING,
                      ),
                  )
                }

                // Incrementally update the streamed partial results.
                val latencyMs: Long = if (done) System.currentTimeMillis() - start else -1
                if (partialResult.isNotEmpty() || wasLoading || done) {
                  updateLastTextMessageContentIncrementally(
                    model = model,
                    partialContent = partialResult,
                    latencyMs = latencyMs.toFloat(),
                  )
                }
              }

              if (firstRun) {
                firstRun = false
                setPreparing(false)
                onFirstToken(model)
              }

              if (done) {
                val finalLastMessage = getLastMessage(model = model)
                if (finalLastMessage?.type == ChatMessageType.THINKING) {
                  val thinkingMsg = finalLastMessage as ChatMessageThinking
                  if (thinkingMsg.inProgress) {
                    replaceLastMessage(
                      model = model,
                      message =
                        ChatMessageThinking(
                          content = thinkingMsg.content,
                          inProgress = false,
                          side = thinkingMsg.side,
                          accelerator = thinkingMsg.accelerator,
                          hideSenderLabel = thinkingMsg.hideSenderLabel,
                        ),
                      type = ChatMessageType.THINKING,
                    )
                  }
                }
                setInProgress(false)
                onResponseComplete(model)
                onDone()
              }
            }
          }

        val cleanUpListener: () -> Unit = {
          setInProgress(false)
          setPreparing(false)
        }

        val errorListener: (String) -> Unit = { message ->
          Log.e(TAG, "Error occurred while running inference")
          setInProgress(false)
          setPreparing(false)
          onError(message)
        }

        val enableThinking =
          allowThinking &&
            model.getBooleanConfigValue(key = ConfigKeys.ENABLE_THINKING, defaultValue = false)
        val extraContext = if (enableThinking) mapOf("enable_thinking" to "true") else null

        val augmentedInput = if (input.isNotEmpty()) augmentInput(model, input) else input

        model.runtimeHelper.runInference(
          model = model,
          input = augmentedInput,
          images = images,
          audioClips = audioClips,
          resultListener = resultListener,
          cleanUpListener = cleanUpListener,
          onError = errorListener,
          coroutineScope = viewModelScope,
          extraContext = extraContext,
        )
      } catch (e: Exception) {
        Log.e(TAG, "Error occurred while running inference", e)
        setInProgress(false)
        setPreparing(false)
        onError(e.message ?: "")
      }
    }
  }

  fun stopResponse(model: Model) {
    Log.d(TAG, "Stopping response for model ${model.name}...")
    if (getLastMessage(model = model) is ChatMessageLoading) {
      removeLastMessage(model = model)
    }
    setInProgress(false)
    model.runtimeHelper.stopResponse(model)
    Log.d(TAG, "Done stopping response")
  }

  fun resetSession(
    task: Task,
    model: Model,
    systemInstruction: Contents? = null,
    tools: List<ToolProvider> = listOf(),
    supportImage: Boolean = false,
    supportAudio: Boolean = false,
    onDone: () -> Unit = {},
    enableConversationConstrainedDecoding: Boolean = false,
  ) {
    viewModelScope.launch(Dispatchers.Default) {
      setIsResettingSession(true)
      clearAllMessages(model = model)
      onSessionReset(model)
      stopResponse(model = model)

      while (true) {
        try {
          model.runtimeHelper.resetConversation(
            model = model,
            supportImage = supportImage,
            supportAudio = supportAudio,
            systemInstruction = systemInstruction,
            tools = tools,
            enableConversationConstrainedDecoding = enableConversationConstrainedDecoding,
          )
          break
        } catch (e: Exception) {
          Log.d(TAG, "Failed to reset session. Trying again")
        }
        delay(200)
      }
      setIsResettingSession(false)
      onDone()
    }
  }

  fun runAgain(
    model: Model,
    message: ChatMessageText,
    onError: (String) -> Unit,
    allowThinking: Boolean = false,
  ) {
    viewModelScope.launch(Dispatchers.Default) {
      // Wait for model to be initialized.
      while (model.instance == null) {
        delay(100)
      }

      // Clone the clicked message and add it.
      addMessage(model = model, message = message.clone())

      // Run inference.
      generateResponse(
        model = model,
        input = message.content,
        onError = onError,
        allowThinking = allowThinking,
      )
    }
  }

  fun handleError(
    context: Context,
    task: Task,
    model: Model,
    modelManagerViewModel: ModelManagerViewModel,
    errorMessage: String,
  ) {
    // Remove the "loading" message.
    if (getLastMessage(model = model) is ChatMessageLoading) {
      removeLastMessage(model = model)
    }

    // Show error message.
    addMessage(model = model, message = ChatMessageError(content = errorMessage))

    // Clean up and re-initialize.
    viewModelScope.launch(Dispatchers.Default) {
      modelManagerViewModel.cleanupModel(
        context = context,
        task = task,
        model = model,
        onDone = {
          modelManagerViewModel.initializeModel(context = context, task = task, model = model)

          // Add a warning message for re-initializing the session.
          addMessage(
            model = model,
            message = ChatMessageWarning(content = "Session re-initialized"),
          )
        },
      )
    }
  }
}

@HiltViewModel
class LlmChatViewModel
@Inject
constructor(
  private val conversationRepository: ConversationRepository,
  val embeddingModelRepository: EmbeddingModelRepository,
) : LlmChatViewModelBase() {

  private val loadedModels = mutableSetOf<String>()

  /** Guard that prevents re-persisting messages that are being restored from the DB. */
  @Volatile private var isLoadingHistory = false

  private val _searchResults = MutableStateFlow<List<ScoredMessage>>(emptyList())
  val searchResults: StateFlow<List<ScoredMessage>> = _searchResults.asStateFlow()

  private val _ragEnabled = MutableStateFlow(true)
  val ragEnabled: StateFlow<Boolean> = _ragEnabled.asStateFlow()

  fun toggleRag() { _ragEnabled.value = !_ragEnabled.value }

  private val _sessions = MutableStateFlow<List<ConversationSession>>(emptyList())
  val sessions: StateFlow<List<ConversationSession>> = _sessions.asStateFlow()

  private val _currentSessionId = MutableStateFlow<String?>(null)
  val currentSessionId: StateFlow<String?> = _currentSessionId.asStateFlow()

  private val _debugStats = MutableStateFlow<VectorStoreDebugStats?>(null)
  val debugStats: StateFlow<VectorStoreDebugStats?> = _debugStats.asStateFlow()

  /** Results from the most recent brute-force search (bypasses IVF index). */
  private val _bruteForceResults = MutableStateFlow<List<ScoredMessage>>(emptyList())
  val bruteForceResults: StateFlow<List<ScoredMessage>> = _bruteForceResults.asStateFlow()

  /**
   * Norm of the last embedding produced by the model for a debug probe query.
   * 0.0 means the model returned a zero vector; null means no probe has run yet.
   */
  private val _lastProbeNorm = MutableStateFlow<Double?>(null)
  val lastProbeNorm: StateFlow<Double?> = _lastProbeNorm.asStateFlow()

  fun searchConversation(query: String, modelId: String) {
    viewModelScope.launch(Dispatchers.IO) {
      _searchResults.value =
        if (query.isBlank() || !embeddingModelRepository.isEmbeddingReady) emptyList()
        else conversationRepository.searchSimilarWithScores(
          queryText = query,
          modelId = modelId,
          topK = 10,
        )
      // Refresh debug stats after every search so counts stay current.
      _debugStats.value = conversationRepository.getDebugStats()
    }
  }

  fun refreshDebugStats() {
    viewModelScope.launch(Dispatchers.IO) {
      _debugStats.value = conversationRepository.getDebugStats()
    }
  }

  fun reEmbedZeroVectors() {
    viewModelScope.launch(Dispatchers.IO) {
      conversationRepository.reEmbedZeroVectors()
      _debugStats.value = conversationRepository.getDebugStats()
    }
  }

  fun reEmbedAll() {
    viewModelScope.launch(Dispatchers.IO) {
      val count = conversationRepository.reEmbedAll()
      Log.i(TAG, "reEmbedAll: updated $count messages")
      _debugStats.value = conversationRepository.getDebugStats()
    }
  }

  fun runBruteForceSearch(query: String) {
    viewModelScope.launch(Dispatchers.IO) {
      _bruteForceResults.value = conversationRepository.searchBruteForce(queryText = query, topK = 10)
    }
  }

  /**
   * Embeds [text] and stores its L2 norm in [lastProbeNorm].
   * Lets the debug UI immediately check whether the embedding model is producing real vectors.
   */
  fun probeEmbedding(text: String) {
    viewModelScope.launch(Dispatchers.IO) {
      val emb = embeddingModelRepository.embed(text)
      _lastProbeNorm.value = emb.fold(0.0) { acc, v -> acc + v * v }.let { Math.sqrt(it) }
    }
  }

  fun clearSearch() {
    _searchResults.value = emptyList()
  }

  init {
    // When the embedding model switches, the DB is already cleared by EmbeddingModelRepository.
    // Reset in-memory state so the next loadHistory() call fetches a fresh (empty) history.
    viewModelScope.launch {
      embeddingModelRepository.switchEvents.collect {
        loadedModels.clear()
        clearAllMessages()
        _sessions.value = emptyList()
        _currentSessionId.value = null
        _debugStats.value = null
      }
    }
  }

  /**
   * Loads persisted history for [model].
   * Resumes the most recent session if one exists; otherwise prepares a new session ID.
   */
  override fun loadHistory(model: Model) {
    if (model.name.isEmpty() || model.name in loadedModels) return
    loadedModels.add(model.name)
    viewModelScope.launch(Dispatchers.IO) {
      val existingSessions = conversationRepository.getSessions(model.name)
      _sessions.value = existingSessions

      if (existingSessions.isEmpty()) {
        _currentSessionId.value = UUID.randomUUID().toString()
        return@launch
      }

      val latest = existingSessions.first()
      _currentSessionId.value = latest.sessionId

      isLoadingHistory = true
      val history = conversationRepository.getMessagesForSession(latest.sessionId)
      history.forEach { msg -> addMessage(model, msg) }
      isLoadingHistory = false
    }
  }

  /** Persist USER text messages immediately when they are added. */
  override fun onMessageAdded(model: Model, message: ChatMessage) {
    if (isLoadingHistory) return
    val sessionId = _currentSessionId.value ?: return
    if (message is ChatMessageText && message.side == ChatSide.USER) {
      viewModelScope.launch(Dispatchers.IO) {
        conversationRepository.saveMessage(model.name, sessionId, message)
        _sessions.value = conversationRepository.getSessions(model.name)
      }
    }
  }

  /** Persist the completed AGENT reply after response streaming finishes. */
  override fun onResponseComplete(model: Model) {
    val last = getLastMessage(model)
    val sessionId = _currentSessionId.value ?: return
    if (last is ChatMessageText && last.side == ChatSide.AGENT) {
      viewModelScope.launch(Dispatchers.IO) {
        conversationRepository.saveMessage(model.name, sessionId, last)
      }
    }
  }

  /**
   * Retrieves semantically similar past messages and prepends them as context before
   * the user's current [input] is sent to the LLM.
   *
   * Skipped when the embedding model is not yet loaded or no similar messages exist.
   */
  override suspend fun augmentInput(model: Model, input: String): String {
    if (!_ragEnabled.value) {
      Log.d(TAG, "RAG: disabled by user, skipping augmentation")
      return input
    }
    if (!embeddingModelRepository.isEmbeddingReady) {
      Log.d(TAG, "RAG: embedding model not ready, skipping augmentation")
      return input
    }
    val maxDistance = model.getFloatConfigValue(
      key = ConfigKeys.RAG_MAX_DISTANCE,
      defaultValue = DEFAULT_RAG_MAX_DISTANCE,
    )
    val hits = withContext(Dispatchers.IO) {
      conversationRepository.searchSimilar(
        queryText = input,
        modelId = model.name,
        topK = 5,
        maxDistance = maxDistance,
      )
    }
    Log.d(TAG, "RAG: query='$input' hits=${hits.size}")
    if (hits.isEmpty()) return input
    val contextBlock = buildString {
      appendLine("Relevant prior conversation:")
      hits.forEach { msg ->
        val label = if (msg.side == com.google.ai.edge.gallery.ui.common.chat.ChatSide.USER) "User" else "Assistant"
        appendLine("$label: ${msg.content}")
      }
      appendLine()
    }
    Log.d(TAG, "RAG: augmented prompt:\n$contextBlock$input")
    return "$contextBlock$input"
  }

  /**
   * "New chat": generates a fresh session ID so the next messages go into a new session.
   * Old sessions are preserved and visible in the history panel.
   */
  override fun onSessionReset(model: Model) {
    _currentSessionId.value = UUID.randomUUID().toString()
    viewModelScope.launch(Dispatchers.IO) {
      _sessions.value = conversationRepository.getSessions(model.name)
    }
  }

  /**
   * Loads messages from an existing [sessionId] into the chat view for [model].
   * Clears the current in-memory message list and replaces it with the session's messages.
   * Does not reset the LLM runtime context.
   */
  fun switchToSession(sessionId: String, model: Model) {
    _currentSessionId.value = sessionId
    loadedModels.remove(model.name)
    clearAllMessages(model)
    viewModelScope.launch(Dispatchers.IO) {
      isLoadingHistory = true
      val messages = conversationRepository.getMessagesForSession(sessionId)
      messages.forEach { msg -> addMessage(model, msg) }
      isLoadingHistory = false
    }
  }

  /**
   * Permanently deletes [sessionId] from the DB.
   * If the deleted session was active, starts a new session.
   */
  fun deleteSession(sessionId: String, model: Model) {
    viewModelScope.launch(Dispatchers.IO) {
      conversationRepository.deleteSession(sessionId)
      val updated = conversationRepository.getSessions(model.name)
      _sessions.value = updated
      if (_currentSessionId.value == sessionId) {
        _currentSessionId.value = UUID.randomUUID().toString()
        clearAllMessages(model)
      }
    }
  }
}

@HiltViewModel class LlmAskImageViewModel @Inject constructor() : LlmChatViewModelBase()

@HiltViewModel class LlmAskAudioViewModel @Inject constructor() : LlmChatViewModelBase()
