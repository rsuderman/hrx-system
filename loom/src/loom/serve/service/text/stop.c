// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/stop.h"

#include <string.h>

#include "iree/base/internal/unicode.h"

static iree_status_t loom_serve_text_stop_parse_pattern(
    void* user_data, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_text_stop_t* stop = user_data;
  if (type != IREE_JSON_VALUE_TYPE_STRING ||
      index >= LOOM_SERVE_TEXT_STOP_MAX_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stop must contain 1 to 4 strings");
  }
  iree_host_size_t length = 0;
  iree_status_t status =
      iree_json_unescape_string(value, sizeof(stop->patterns[index].bytes),
                                stop->patterns[index].bytes, &length);
  if (iree_status_is_resource_exhausted(status)) {
    iree_status_ignore(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "stop strings must contain 1 to 256 decoded bytes");
  }
  IREE_RETURN_IF_ERROR(status);
  if (!length || length > LOOM_SERVE_TEXT_STOP_MAX_LENGTH ||
      !iree_unicode_utf8_validate(
          iree_make_string_view(stop->patterns[index].bytes, length))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "stop strings must contain 1 to 256 decoded UTF-8 bytes");
  }
  stop->patterns[index].length = length;
  stop->count = index + 1;
  return iree_ok_status();
}

iree_status_t loom_serve_text_stop_allocate(iree_json_value_type_t type,
                                            iree_string_view_t value,
                                            iree_allocator_t allocator,
                                            loom_serve_text_stop_t** out_stop) {
  *out_stop = NULL;
  if (!value.data || type == IREE_JSON_VALUE_TYPE_NULL) {
    return iree_ok_status();
  }
  loom_serve_text_stop_t* stop = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(allocator, sizeof(*stop), (void**)&stop));
  iree_status_t status;
  if (type == IREE_JSON_VALUE_TYPE_STRING) {
    status = loom_serve_text_stop_parse_pattern(stop, 0, type, value);
  } else if (type == IREE_JSON_VALUE_TYPE_ARRAY) {
    status = iree_json_enumerate_array_typed(
        value, loom_serve_text_stop_parse_pattern, stop);
    if (iree_status_is_ok(status) && !stop->count) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "stop must contain 1 to 4 strings");
    }
  } else {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "stop must be a string, string array, or null");
  }
  if (iree_status_is_ok(status)) {
    *out_stop = stop;
  } else {
    iree_allocator_free(allocator, stop);
  }
  return status;
}

iree_status_t loom_serve_text_stop_feed(loom_serve_text_stop_t* stop,
                                        iree_string_view_t text,
                                        iree_string_builder_t* output) {
  if (!stop) {
    return iree_string_builder_append_string(output, text);
  }
  if (stop->matched || !text.size) {
    return iree_ok_status();
  }
  char* safe = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      output, text.size + stop->pending_length, &safe, &capacity));
  iree_host_size_t safe_length = 0;
  for (iree_host_size_t i = 0; i < text.size; ++i) {
    // Before adding a byte, pending is a proper pattern prefix (at most 255
    // bytes). Check every suffix before releasing bytes for this step.
    stop->pending[stop->pending_length++] = text.data[i];
    iree_host_size_t match_length = 0;
    iree_host_size_t keep_length = 0;
    for (iree_host_size_t p = 0; p < stop->count; ++p) {
      const iree_host_size_t length = stop->patterns[p].length;
      if (length <= stop->pending_length && length > match_length &&
          memcmp(stop->pending + stop->pending_length - length,
                 stop->patterns[p].bytes, length) == 0) {
        match_length = length;
      }
      iree_host_size_t prefix = iree_min(length - 1, stop->pending_length);
      for (; prefix > keep_length; --prefix) {
        if (memcmp(stop->pending + stop->pending_length - prefix,
                   stop->patterns[p].bytes, prefix) == 0) {
          keep_length = prefix;
          break;
        }
      }
    }
    const iree_host_size_t released =
        stop->pending_length - (match_length ? match_length : keep_length);
    memcpy(safe + safe_length, stop->pending, released);
    safe_length += released;
    if (match_length) {
      stop->matched = true;
      stop->pending_length = 0;
      break;
    }
    memmove(stop->pending, stop->pending + released, keep_length);
    stop->pending_length = keep_length;
  }
  iree_string_builder_commit_append(output, safe_length);
  return iree_ok_status();
}

iree_status_t loom_serve_text_stop_flush(loom_serve_text_stop_t* stop,
                                         iree_string_builder_t* output) {
  if (!stop || stop->matched) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
      output, iree_make_string_view(stop->pending, stop->pending_length)));
  stop->pending_length = 0;
  return iree_ok_status();
}
