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

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.BugReport
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.KeyboardArrowUp
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.SmartToy
import androidx.compose.material.icons.rounded.Person
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.data.ScoredMessage
import com.google.ai.edge.gallery.data.VectorStoreDebugStats
import com.google.ai.edge.gallery.ui.common.chat.ChatSide
import kotlinx.coroutines.delay

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ConversationSearchSheet(
  viewModel: LlmChatViewModel,
  modelId: String,
  onDismiss: () -> Unit,
) {
  val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
  val results by viewModel.searchResults.collectAsState()
  val bruteForceResults by viewModel.bruteForceResults.collectAsState()
  val debugStats by viewModel.debugStats.collectAsState()
  val lastProbeNorm by viewModel.lastProbeNorm.collectAsState()
  val embeddingReady by viewModel.embeddingModelRepository.isEmbeddingReadyFlow.collectAsState()
  val loadError by viewModel.embeddingModelRepository.loadError.collectAsState()
  var query by remember { mutableStateOf("") }
  val focusRequester = remember { FocusRequester() }

  // Debounced search: wait 300 ms after the user stops typing before querying.
  LaunchedEffect(query) {
    delay(300)
    viewModel.searchConversation(query, modelId)
  }

  // Load debug stats and auto-focus the search field when the sheet opens.
  LaunchedEffect(Unit) {
    focusRequester.requestFocus()
    viewModel.refreshDebugStats()
  }

  ModalBottomSheet(
    onDismissRequest = onDismiss,
    sheetState = sheetState,
    modifier = Modifier.fillMaxHeight(0.85f),
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .navigationBarsPadding()
        .padding(bottom = 16.dp),
    ) {
      Text(
        "Search conversations",
        style = MaterialTheme.typography.titleLarge,
        fontWeight = FontWeight.SemiBold,
        modifier = Modifier.padding(horizontal = 20.dp),
      )
      Spacer(Modifier.height(12.dp))

      OutlinedTextField(
        value = query,
        onValueChange = { query = it },
        placeholder = { Text("Search past messages…") },
        leadingIcon = {
          Icon(Icons.Rounded.Search, contentDescription = null, modifier = Modifier.size(20.dp))
        },
        singleLine = true,
        shape = RoundedCornerShape(28.dp),
        modifier = Modifier
          .fillMaxWidth()
          .padding(horizontal = 20.dp)
          .focusRequester(focusRequester),
      )

      Spacer(Modifier.height(16.dp))

      when {
        !embeddingReady -> {
          val isDownloaded = viewModel.embeddingModelRepository.isSelectedModelDownloaded()
          Column(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 32.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
          ) {
            Text(
              if (loadError != null)
                "Embedding model failed to load."
              else if (isDownloaded)
                "Embedding model downloaded but not active. Tap the brain icon and press \"Activate\"."
              else
                "Download an embedding model to enable semantic search. Tap the brain icon to get started.",
              style = MaterialTheme.typography.bodyMedium,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (loadError != null) {
              Text(
                "Error: $loadError",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error,
              )
            }
          }
        }

        query.isBlank() -> {
          Box(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 32.dp),
            contentAlignment = Alignment.Center,
          ) {
            Text(
              "Type to search past conversations.",
              style = MaterialTheme.typography.bodyMedium,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }

        results.isEmpty() -> {
          Box(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 32.dp),
            contentAlignment = Alignment.Center,
          ) {
            Text(
              "No matching messages found.",
              style = MaterialTheme.typography.bodyMedium,
              color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
        }

        else -> {
          LazyColumn {
            items(results) { scored ->
              SearchResultRow(scored)
              HorizontalDivider(modifier = Modifier.padding(horizontal = 20.dp))
            }
          }
        }
      }

      Spacer(Modifier.height(8.dp))
      DebugStatsPanel(
        stats = debugStats,
        lastProbeNorm = lastProbeNorm,
        bruteForceResults = bruteForceResults,
        query = query,
        onRefresh = { viewModel.refreshDebugStats() },
        onReEmbed = { viewModel.reEmbedZeroVectors() },
        onReEmbedAll = { viewModel.reEmbedAll() },
        onProbeEmbed = { viewModel.probeEmbedding(query.ifBlank { "hello world" }) },
        onBruteForce = { viewModel.runBruteForceSearch(query.ifBlank { "hello" }) },
      )
    }
  }
}

@Composable
private fun DebugStatsPanel(
  stats: VectorStoreDebugStats?,
  lastProbeNorm: Double?,
  bruteForceResults: List<ScoredMessage>,
  query: String,
  onRefresh: () -> Unit,
  onReEmbed: () -> Unit,
  onReEmbedAll: () -> Unit,
  onProbeEmbed: () -> Unit,
  onBruteForce: () -> Unit,
) {
  var expanded by remember { mutableStateOf(false) }

  Surface(
    color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
    shape = RoundedCornerShape(12.dp),
    modifier = Modifier
      .fillMaxWidth()
      .padding(horizontal = 20.dp),
  ) {
    Column(modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)) {
      // Header row — always visible
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .clickable { expanded = !expanded },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          Icon(
            Icons.Rounded.BugReport,
            contentDescription = null,
            modifier = Modifier.size(16.dp),
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
          )
          Text(
            "Vector store debug",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
          IconButton(onClick = onRefresh, modifier = Modifier.size(32.dp)) {
            Icon(
              Icons.Rounded.Refresh,
              contentDescription = "Refresh stats",
              modifier = Modifier.size(16.dp),
              tint = MaterialTheme.colorScheme.onSurfaceVariant,
            )
          }
          Icon(
            if (expanded) Icons.Rounded.KeyboardArrowUp else Icons.Rounded.KeyboardArrowDown,
            contentDescription = null,
            modifier = Modifier.size(18.dp),
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
          )
        }
      }

      AnimatedVisibility(visible = expanded) {
        Column(
          modifier = Modifier.padding(top = 8.dp),
          verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          // ── DB stats ─────────────────────────────────────────────────
          if (stats == null) {
            Text("Loading…", style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.onSurfaceVariant)
          } else {
            val zeroPercent = if (stats.totalMessages > 0)
              stats.zeroVectorMessages * 100 / stats.totalMessages else 0
            Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
              DebugRow("Messages in DB", "${stats.totalMessages}")
              DebugRow("Sessions in DB", "${stats.sessions}")
              DebugRow(
                "Zero-vector messages",
                "${stats.zeroVectorMessages} / ${stats.totalMessages} ($zeroPercent%)",
                highlight = stats.zeroVectorMessages > 0,
              )
              DebugRow("Embedding dims", "${stats.embeddingDimensions}")
            }
            if (stats.zeroVectorMessages > 0) {
              OutlinedButton(onClick = onReEmbed, modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.AutoFixHigh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Re-embed ${stats.zeroVectorMessages} zero-vector messages")
              }
            }
            if (stats.totalMessages > 0) {
              OutlinedButton(onClick = onReEmbedAll, modifier = Modifier.fillMaxWidth()) {
                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                Spacer(Modifier.width(6.dp))
                Text("Re-embed ALL ${stats.totalMessages} messages (fix stale vectors)")
              }
            }
          }

          HorizontalDivider()

          // ── Embedding probe ───────────────────────────────────────────
          Text("Embedding model probe", style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
          Text(
            "Embeds \"${query.ifBlank { "hello world" }}\" and reports the L2 norm. " +
              "Norm=0 means the model returned a zero vector.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
          if (lastProbeNorm != null) {
            val normBad = lastProbeNorm == 0.0
            DebugRow(
              "Query embedding norm",
              "%.4f".format(lastProbeNorm),
              highlight = normBad,
            )
            if (normBad) {
              Text(
                "⚠ Model is returning zero vectors — embedding is not working.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error,
              )
            }
          }
          OutlinedButton(onClick = onProbeEmbed, modifier = Modifier.fillMaxWidth()) {
            Text("Probe embedding model")
          }

          HorizontalDivider()

          // ── Brute-force search ────────────────────────────────────────
          Text("Brute-force search (no index)", style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
          Text(
            "Computes cosine similarity in Kotlin. If this returns real scores but IVF search " +
              "returns 1.0, the index is the problem. Skips zero-vector docs.",
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
          )
          OutlinedButton(onClick = onBruteForce, modifier = Modifier.fillMaxWidth()) {
            Text("Run brute-force search")
          }
          if (bruteForceResults.isNotEmpty()) {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
              bruteForceResults.take(5).forEach { scored ->
                val sim = 1f - scored.distance
                Row(
                  modifier = Modifier.fillMaxWidth(),
                  horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                  Text(
                    scored.message.content.take(40),
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.weight(1f),
                    overflow = TextOverflow.Ellipsis,
                    maxLines = 1,
                  )
                  Spacer(Modifier.width(8.dp))
                  Text(
                    "sim %.3f".format(sim),
                    style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                    color = when {
                      sim >= 0.75f -> MaterialTheme.colorScheme.primary
                      sim >= 0.60f -> MaterialTheme.colorScheme.secondary
                      else -> MaterialTheme.colorScheme.error
                    },
                  )
                }
              }
            }
          } else if (bruteForceResults.isEmpty() && stats != null && stats.totalMessages > 0) {
            Text(
              "No results — all stored embeddings may be zero vectors.",
              style = MaterialTheme.typography.bodySmall,
              color = MaterialTheme.colorScheme.error,
            )
          }
        }
      }
    }
  }
}

@Composable
private fun DebugRow(label: String, value: String, highlight: Boolean = false) {
  Row(
    modifier = Modifier.fillMaxWidth(),
    horizontalArrangement = Arrangement.SpaceBetween,
  ) {
    Text(
      label,
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    Text(
      value,
      style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
      color = if (highlight) MaterialTheme.colorScheme.error
              else MaterialTheme.colorScheme.onSurface,
      fontWeight = if (highlight) FontWeight.SemiBold else FontWeight.Normal,
    )
  }
}

@Composable
private fun SearchResultRow(scored: ScoredMessage) {
  val message = scored.message
  val isUser = message.side == ChatSide.USER
  val similarity = 1f - scored.distance
  Row(
    modifier = Modifier
      .fillMaxWidth()
      .padding(horizontal = 20.dp, vertical = 12.dp),
    horizontalArrangement = Arrangement.spacedBy(12.dp),
    verticalAlignment = Alignment.Top,
  ) {
    Box(
      modifier = Modifier
        .size(32.dp)
        .clip(RoundedCornerShape(50))
        .background(
          if (isUser) MaterialTheme.colorScheme.primaryContainer
          else MaterialTheme.colorScheme.secondaryContainer
        ),
      contentAlignment = Alignment.Center,
    ) {
      Icon(
        imageVector = if (isUser) Icons.Rounded.Person else Icons.Rounded.SmartToy,
        contentDescription = null,
        modifier = Modifier.size(18.dp),
        tint = if (isUser) MaterialTheme.colorScheme.onPrimaryContainer
               else MaterialTheme.colorScheme.onSecondaryContainer,
      )
    }

    Column(modifier = Modifier.weight(1f)) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
      ) {
        Text(
          text = if (isUser) "You" else "Assistant",
          style = MaterialTheme.typography.labelMedium,
          fontWeight = FontWeight.SemiBold,
          color = if (isUser) MaterialTheme.colorScheme.primary
                  else MaterialTheme.colorScheme.secondary,
        )
        Spacer(Modifier.width(8.dp))
        // Similarity badge: color shifts green→yellow→red as score drops
        val badgeColor = when {
          similarity >= 0.75f -> MaterialTheme.colorScheme.primary
          similarity >= 0.60f -> MaterialTheme.colorScheme.secondary
          else -> MaterialTheme.colorScheme.error
        }
        Text(
          text = "sim %.2f".format(similarity),
          style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
          color = badgeColor,
        )
      }
      Spacer(Modifier.height(2.dp))
      Text(
        text = message.content,
        style = MaterialTheme.typography.bodyMedium,
        maxLines = 3,
        overflow = TextOverflow.Ellipsis,
        color = MaterialTheme.colorScheme.onSurface,
      )
    }
  }
}
