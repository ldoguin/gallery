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

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.ListItem
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.google.ai.edge.gallery.data.ConversationSession
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale

@Composable
fun ConversationHistoryPanel(
  sessions: List<ConversationSession>,
  currentSessionId: String?,
  onSessionSelected: (String) -> Unit,
  onNewSession: () -> Unit,
  onDeleteSession: (String) -> Unit,
  modifier: Modifier = Modifier,
) {
  Column(
    modifier = modifier
      .fillMaxHeight()
      .padding(top = 16.dp),
  ) {
    // Header
    Text(
      text = "Conversations",
      style = MaterialTheme.typography.titleMedium,
      fontWeight = FontWeight.SemiBold,
      modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
    )

    // New chat button
    FilledTonalButton(
      onClick = onNewSession,
      modifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 16.dp, vertical = 4.dp),
    ) {
      Icon(
        imageVector = Icons.Rounded.Add,
        contentDescription = null,
        modifier = Modifier.size(18.dp),
      )
      Spacer(modifier = Modifier.size(8.dp))
      Text("New Chat")
    }

    Spacer(modifier = Modifier.height(8.dp))
    HorizontalDivider()

    if (sessions.isEmpty()) {
      Column(
        modifier = Modifier
          .fillMaxWidth()
          .padding(24.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(8.dp),
      ) {
        Text(
          text = "No conversations yet",
          style = MaterialTheme.typography.bodyMedium,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
          text = "Send a message to start",
          style = MaterialTheme.typography.bodySmall,
          color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
    } else {
      LazyColumn(modifier = Modifier.weight(1f)) {
        items(sessions, key = { it.sessionId }) { session ->
          val isActive = session.sessionId == currentSessionId
          SessionItem(
            session = session,
            isActive = isActive,
            onSelected = { onSessionSelected(session.sessionId) },
            onDelete = { onDeleteSession(session.sessionId) },
          )
        }
      }
    }
  }
}

@Composable
private fun SessionItem(
  session: ConversationSession,
  isActive: Boolean,
  onSelected: () -> Unit,
  onDelete: () -> Unit,
) {
  ListItem(
    headlineContent = {
      Text(
        text = session.title.ifBlank { "Empty conversation" },
        maxLines = 2,
        overflow = TextOverflow.Ellipsis,
        style = MaterialTheme.typography.bodyMedium,
        fontWeight = if (isActive) FontWeight.SemiBold else FontWeight.Normal,
      )
    },
    supportingContent = {
      Text(
        text = formatSessionDate(session.createdAt),
        style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant,
      )
    },
    trailingContent = {
      IconButton(onClick = onDelete, modifier = Modifier.size(36.dp)) {
        Icon(
          imageVector = Icons.Rounded.Delete,
          contentDescription = "Delete conversation",
          modifier = Modifier.size(18.dp),
          tint = MaterialTheme.colorScheme.onSurfaceVariant,
        )
      }
    },
    colors = if (isActive) {
      ListItemDefaults.colors(
        containerColor = MaterialTheme.colorScheme.secondaryContainer,
      )
    } else {
      ListItemDefaults.colors()
    },
    modifier = Modifier.clickable(onClick = onSelected),
  )
  HorizontalDivider(
    modifier = Modifier.padding(horizontal = 16.dp),
    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f),
  )
}

private fun formatSessionDate(timestamp: Long): String {
  val now = System.currentTimeMillis()
  val todayStart = Calendar.getInstance().apply {
    set(Calendar.HOUR_OF_DAY, 0)
    set(Calendar.MINUTE, 0)
    set(Calendar.SECOND, 0)
    set(Calendar.MILLISECOND, 0)
  }.timeInMillis
  val yesterdayStart = todayStart - 24 * 3600 * 1000L

  return when {
    timestamp >= todayStart ->
      SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date(timestamp))
    timestamp >= yesterdayStart -> "Yesterday"
    now - timestamp < 7 * 24 * 3600 * 1000L -> {
      val days = ((now - timestamp) / (24 * 3600 * 1000L)).toInt()
      "$days days ago"
    }
    else ->
      SimpleDateFormat("MMM d", Locale.getDefault()).format(Date(timestamp))
  }
}
