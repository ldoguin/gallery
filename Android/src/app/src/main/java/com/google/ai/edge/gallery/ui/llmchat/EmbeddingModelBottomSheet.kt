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

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.runtime.collectAsState
import com.google.ai.edge.gallery.data.AVAILABLE_EMBEDDING_MODELS
import com.google.ai.edge.gallery.data.EmbeddingModelDef
import com.google.ai.edge.gallery.data.EmbeddingModelRepository
import kotlinx.coroutines.launch

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun EmbeddingModelBottomSheet(
  embeddingModelRepository: EmbeddingModelRepository,
  onDismiss: () -> Unit,
) {
  val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
  val scope = rememberCoroutineScope()

  val selectedModel by embeddingModelRepository.selectedModel.collectAsState()
  val downloadProgress by embeddingModelRepository.downloadProgress.collectAsState()
  val embeddingReady by embeddingModelRepository.isEmbeddingReadyFlow.collectAsState()

  ModalBottomSheet(
    onDismissRequest = onDismiss,
    sheetState = sheetState,
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 20.dp)
        .navigationBarsPadding()
        .padding(bottom = 24.dp),
    ) {
      Text(
        "Embedding Model",
        style = MaterialTheme.typography.titleLarge,
        fontWeight = FontWeight.SemiBold,
      )
      Spacer(Modifier.height(4.dp))
      Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        Icon(
          Icons.Rounded.Warning,
          contentDescription = null,
          tint = MaterialTheme.colorScheme.secondary,
          modifier = Modifier.size(16.dp),
        )
        Text(
          "Switching models clears all stored chat history.",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.secondary,
        )
      }
      Spacer(Modifier.height(16.dp))

      AVAILABLE_EMBEDDING_MODELS.forEachIndexed { index, model ->
        if (index > 0) {
          HorizontalDivider(modifier = Modifier.padding(vertical = 12.dp))
        }
        val isSelected = model.id == selectedModel.id
        val isDownloaded = embeddingModelRepository.isDownloaded(model)
        EmbeddingModelRow(
          model = model,
          isSelected = isSelected,
          isLoaded = isSelected && embeddingReady,
          progress = downloadProgress[model.id],
          isDownloaded = isDownloaded,
          onSwitch = {
            scope.launch {
              embeddingModelRepository.switchTo(model)
              onDismiss()
            }
          },
          onDownload = {
            scope.launch { embeddingModelRepository.download(model) }
          },
          onDelete = { embeddingModelRepository.delete(model) },
        )
      }
    }
  }
}

@Composable
private fun EmbeddingModelRow(
  model: EmbeddingModelDef,
  isSelected: Boolean,
  isLoaded: Boolean,
  isDownloaded: Boolean,
  progress: Float?,
  onSwitch: () -> Unit,
  onDownload: () -> Unit,
  onDelete: () -> Unit,
) {
  Column(modifier = Modifier.fillMaxWidth()) {
    Row(
      modifier = Modifier.fillMaxWidth(),
      verticalAlignment = Alignment.CenterVertically,
      horizontalArrangement = Arrangement.SpaceBetween,
    ) {
      Column(modifier = Modifier.weight(1f)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
          Text(model.displayName, style = MaterialTheme.typography.bodyLarge, fontWeight = FontWeight.Medium)
          if (isSelected) {
            Icon(
              Icons.Rounded.Check,
              contentDescription = "Active",
              tint = MaterialTheme.colorScheme.primary,
              modifier = Modifier.size(16.dp),
            )
          }
        }
        Text(
          buildString {
            append("${model.dimensions}-dim · ${model.sizeInBytes / 1_000_000} MB")
            if (model.requiresAuth) append(" · HF login required")
          },
          style = MaterialTheme.typography.labelSmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
      Spacer(Modifier.width(12.dp))
      if (progress != null) {
        // Downloading — progress bar shown below; no action buttons.
      } else if (!isDownloaded) {
        OutlinedButton(onClick = onDownload) {
          Icon(Icons.Rounded.Download, contentDescription = null, modifier = Modifier.size(16.dp))
          Spacer(Modifier.width(4.dp))
          Text("Download")
        }
      } else {
        // Model is on disk — show the appropriate primary action plus a delete button.
        Row(verticalAlignment = Alignment.CenterVertically) {
          when {
            isSelected && !isLoaded ->
              Button(onClick = onSwitch) { Text("Activate") }
            !isSelected ->
              Button(onClick = onSwitch) { Text("Use") }
          }
          IconButton(onClick = onDelete) {
            Icon(
              Icons.Rounded.Delete,
              contentDescription = "Delete model",
              tint = MaterialTheme.colorScheme.error,
              modifier = Modifier.size(20.dp),
            )
          }
        }
      }
    }

    Spacer(Modifier.height(4.dp))
    Text(
      model.description,
      style = MaterialTheme.typography.bodySmall,
      color = MaterialTheme.colorScheme.onSurfaceVariant,
    )

    if (progress != null) {
      Spacer(Modifier.height(8.dp))
      LinearProgressIndicator(
        progress = { progress },
        modifier = Modifier.fillMaxWidth(),
      )
      Text(
        "${(progress * 100).toInt()}%",
        style = MaterialTheme.typography.labelSmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    }
  }
}
