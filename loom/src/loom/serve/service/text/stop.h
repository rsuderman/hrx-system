// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_STOP_H_
#define LOOM_SERVE_SERVICE_TEXT_STOP_H_

#include "iree/base/api.h"
#include "iree/base/internal/json.h"

#ifdef __cplusplus
extern "C" {
#endif

// Deliberate request limits for short textual delimiters, independent of the
// response byte budget. These are Loom limits, not OpenAI-specified lengths.
#define LOOM_SERVE_TEXT_STOP_MAX_COUNT 4
#define LOOM_SERVE_TEXT_STOP_MAX_LENGTH 256

// One owned, movable request matcher. Only bytes which could still begin a
// stop remain pending; safe bytes pass to the source output classifier.
typedef struct loom_serve_text_stop_t {
  iree_host_size_t count;
  struct {
    iree_host_size_t length;
    char bytes[LOOM_SERVE_TEXT_STOP_MAX_LENGTH];
  } patterns[LOOM_SERVE_TEXT_STOP_MAX_COUNT];
  iree_host_size_t pending_length;
  char pending[LOOM_SERVE_TEXT_STOP_MAX_LENGTH];
  bool matched;
} loom_serve_text_stop_t;

// Parses a JSON string/array/null value returned by the JSON reader. Omission
// or null returns NULL without allocation. The caller owns a successful result
// through allocator_free, including after movement from pending to live state.
iree_status_t loom_serve_text_stop_allocate(iree_json_value_type_t type,
                                            iree_string_view_t value,
                                            iree_allocator_t allocator,
                                            loom_serve_text_stop_t** out_stop);

// Appends only irrevocably safe bytes. The first completed match wins; matches
// ending on the same byte choose the longest. No bytes are accepted after a
// match. NULL preserves the ordinary append path. Never borrows input bytes.
iree_status_t loom_serve_text_stop_feed(loom_serve_text_stop_t* stop,
                                        iree_string_view_t text,
                                        iree_string_builder_t* output);

// Flushes an unmatched prefix at natural completion. A matched stop never
// flushes its delimiter, even when called again during decoder draining.
iree_status_t loom_serve_text_stop_flush(loom_serve_text_stop_t* stop,
                                         iree_string_builder_t* output);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_STOP_H_
