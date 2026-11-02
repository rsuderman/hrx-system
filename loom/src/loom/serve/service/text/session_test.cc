// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/session.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/tokenizer/decoder.h"
#include "iree/tokenizer/format/huggingface/tokenizer_json.h"
#include "loom/serve/testing/text_policy.h"

namespace {

std::string String(iree_string_view_t value) {
  return std::string(value.data ? value.data : "", value.size);
}

// A legal decoder which defers text to finalize. This independent producer
// forces capacity exhaustion and valid prefixes through the real tokenizer
// wrapper, without adding any test hook to the shipping session path.
struct DeferredDecoder {
  iree_tokenizer_decoder_t base;
  std::string text;
  size_t minimum_capacity = 0;
  int calls = 0;
  struct State {
    iree_tokenizer_decoder_state_t base;
    size_t position = 0;
  };
  static const iree_tokenizer_decoder_vtable_t vtable;
};

const iree_tokenizer_decoder_vtable_t DeferredDecoder::vtable = {
    .destroy =
        [](iree_tokenizer_decoder_t* base) {
          delete reinterpret_cast<DeferredDecoder*>(base);
        },
    .state_initialize =
        [](const iree_tokenizer_decoder_t* decoder, void* storage,
           iree_tokenizer_decoder_state_t** out) {
          auto* state = new (storage) State;
          state->base.decoder = decoder;
          *out = &state->base;
          return iree_ok_status();
        },
    .state_deinitialize = [](iree_tokenizer_decoder_state_t*) {},
    .state_process =
        [](iree_tokenizer_decoder_state_t*,
           iree_tokenizer_string_list_t strings, iree_mutable_string_view_t,
           iree_host_size_t* consumed, iree_host_size_t* written) {
          *consumed = strings.count;
          *written = 0;
          return iree_ok_status();
        },
    .state_finalize =
        [](iree_tokenizer_decoder_state_t* base,
           iree_mutable_string_view_t output, iree_host_size_t* written) {
          auto* state = reinterpret_cast<State*>(base);
          auto* decoder = const_cast<DeferredDecoder*>(
              reinterpret_cast<const DeferredDecoder*>(base->decoder));
          ++decoder->calls;
          *written = 0;
          if (output.size < decoder->minimum_capacity) {
            return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
          }
          *written =
              std::min(output.size, decoder->text.size() - state->position);
          memcpy(output.data, decoder->text.data() + state->position, *written);
          state->position += *written;
          return state->position == decoder->text.size()
                     ? iree_ok_status()
                     : iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED);
        },
    .state_has_pending =
        [](const iree_tokenizer_decoder_state_t* base) {
          const auto* state = reinterpret_cast<const State*>(base);
          const auto* decoder =
              reinterpret_cast<const DeferredDecoder*>(base->decoder);
          return state->position < decoder->text.size();
        },
};

class StopSessionTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    const auto* control = std::getenv("LOOM_SERVE_TEST_STOP_CONTROL");
    const auto* tokenizer = std::getenv("LOOM_SERVE_TEST_CHAT_TOKENIZER");
    ASSERT_NE(control, nullptr);
    ASSERT_NE(tokenizer, nullptr);
    const loom_serve_sources_t sources = {
        .base_directory = IREE_SV("."),
        .control = iree_make_cstring_view(control),
    };
    loom_serve_compilation_report_t report = {};
    IREE_ASSERT_OK(loom_serve_test_text_policy_allocate(
        &sources, iree_make_cstring_view(tokenizer), IREE_SV("{}"), &report,
        iree_allocator_system(), &policy_));
  }
  static void TearDownTestSuite() { loom_serve_test_text_policy_free(policy_); }
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &scratch_);
    loom_serve_text_chat_scratch_initialize(iree_allocator_system(),
                                            &completion_);
    loom_serve_text_tool_calls_initialize(iree_allocator_system(), &calls_);
  }
  void TearDown() override {
    loom_serve_text_session_deinitialize(&session_);
    iree_tokenizer_free(tokenizer_);
    loom_serve_text_tool_calls_deinitialize(&calls_);
    loom_serve_text_chat_scratch_deinitialize(&completion_);
    iree_string_builder_deinitialize(&scratch_);
  }
  void Begin(const char* stop, DeferredDecoder* deferred = nullptr,
             const char* token_json = nullptr) {
    const auto json = IREE_SV(
        R"({"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"helloENDignored":0,"later":1},"merges":[]}})");
    iree_tokenizer_builder_t builder;
    iree_tokenizer_builder_initialize(iree_allocator_system(), &builder);
    IREE_ASSERT_OK(iree_tokenizer_parse_huggingface_json(
        token_json ? iree_make_cstring_view(token_json) : json, &builder));
    if (deferred) {
      iree_tokenizer_decoder_initialize(&deferred->base,
                                        &DeferredDecoder::vtable,
                                        sizeof(DeferredDecoder::State), 0);
      iree_tokenizer_builder_set_decoder(&builder, &deferred->base);
    }
    auto built = iree_tokenizer_builder_build(&builder, &tokenizer_);
    iree_tokenizer_builder_deinitialize(&builder);
    IREE_ASSERT_OK(built);
    IREE_ASSERT_OK(loom_serve_text_session_initialize(
        LOOM_SERVE_TEXT_MODE_GENERATE, tokenizer_, 16, iree_allocator_system(),
        &session_));
    const std::string request =
        R"({"model":"fixture-text","stream":true,"messages":[{"role":"user","content":"a"}],"stop":")" +
        std::string(stop) + R"("})";
    IREE_ASSERT_OK(loom_serve_text_chat_initialize(
        loom_serve_test_text_policy_chat(policy_), IREE_SV("fixture-text"),
        iree_make_string_view(request.data(), request.size()), 1, 8,
        iree_allocator_system(), &session_.request.chat));
    session_.request.consumer = {.self = this, .vtable = &consumer_};
    IREE_ASSERT_OK(loom_serve_text_session_begin(&session_, tokenizer_,
                                                 IREE_SV("fixture-text")));
  }
  void Append(iree_host_size_t count, const int32_t* tokens) {
    IREE_ASSERT_OK(loom_serve_text_session_append_tokens(
        &session_, IREE_SV("fixture-text"), count, tokens, &scratch_, &calls_,
        &completion_, iree_allocator_system()));
  }
  static const loom_serve_text_consumer_vtable_t consumer_;
  inline static loom_serve_test_text_policy_t* policy_ = nullptr;
  iree_tokenizer_t* tokenizer_ = nullptr;
  loom_serve_text_session_t session_ = {};
  iree_string_builder_t scratch_;
  loom_serve_text_chat_scratch_t completion_;
  loom_serve_text_tool_calls_t calls_;
  std::string streamed_, streamed_reasoning_, content_, reasoning_, reason_;
  size_t usage_ = 0;
  int completed_ = 0;
};

const loom_serve_text_consumer_vtable_t StopSessionTest::consumer_ = {
    .begin =
        [](void*, const loom_serve_text_chat_response_t*) {
          return iree_ok_status();
        },
    .append =
        [](void* self, const loom_serve_text_chat_response_t*,
           const loom_serve_text_chat_output_t* output,
           iree_string_builder_t*) {
          auto* test = static_cast<StopSessionTest*>(self);
          (output->kind == LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING
               ? test->streamed_reasoning_
               : test->streamed_) += String(output->text);
          return iree_ok_status();
        },
    .complete =
        [](void* self, const loom_serve_text_chat_response_t* response,
           iree_string_builder_t* content, iree_string_builder_t* reasoning,
           loom_serve_text_tool_calls_t*, iree_string_view_t reason,
           iree_string_builder_t*) {
          auto* test = static_cast<StopSessionTest*>(self);
          test->content_ = String(iree_string_builder_view(content));
          test->reasoning_ = String(iree_string_builder_view(reasoning));
          test->reason_ = String(reason);
          test->usage_ = response->usage.output_tokens;
          ++test->completed_;
          return iree_ok_status();
        },
    .fail = [](void*, loom_serve_text_chat_flags_t,
               iree_status_t status) { return status; },
};

TEST_F(StopSessionTest, StopInsideTokenCountsEntireCommittedBatch) {
  ASSERT_NO_FATAL_FAILURE(Begin("END"));
  const int32_t tokens[] = {0, 1, 1};
  ASSERT_NO_FATAL_FAILURE(Append(IREE_ARRAYSIZE(tokens), tokens));
  EXPECT_EQ(content_, "hello");
  EXPECT_EQ(streamed_, content_);
  EXPECT_EQ(reason_, "stop");
  EXPECT_EQ(usage_, 3u);
  EXPECT_EQ(completed_, 1);
  EXPECT_EQ(session_.request.phase, LOOM_SERVE_TEXT_REQUEST_FINISHING);
  EXPECT_FALSE(session_.completion.reusable);
}

TEST_F(StopSessionTest, StopPreservesSourceReasoningAndTruncatesToolParsing) {
  ASSERT_NO_FATAL_FAILURE(Begin(
      "END", nullptr,
      R"({"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"<think>helloENDignored":0,"later":1},"merges":[]}})"));
  const int32_t tokens[] = {0, 1};
  ASSERT_NO_FATAL_FAILURE(Append(IREE_ARRAYSIZE(tokens), tokens));
  EXPECT_TRUE(content_.empty());
  EXPECT_TRUE(streamed_.empty());
  EXPECT_EQ(reasoning_, "hello");
  EXPECT_EQ(streamed_reasoning_, reasoning_);
  EXPECT_EQ(reason_, "stop");
  EXPECT_EQ(calls_.count, 0u);
}

TEST_F(StopSessionTest, StopMatchesUnicodeAsTokenizerJoinsByteTokens) {
  ASSERT_NO_FATAL_FAILURE(Begin(
      "€", nullptr,
      R"({"decoder":{"type":"ByteFallback"},"model":{"type":"BPE","vocab":{"a":0,"later":1,"<0xE2>":2,"<0x82>":3,"<0xAC>":4},"merges":[]}})"));
  const int32_t tokens[] = {2, 3, 4, 1};
  ASSERT_NO_FATAL_FAILURE(Append(IREE_ARRAYSIZE(tokens), tokens));
  EXPECT_TRUE(content_.empty());
  EXPECT_TRUE(streamed_.empty());
  EXPECT_EQ(reason_, "stop");
  EXPECT_EQ(usage_, 4u);
}

TEST_F(StopSessionTest, StopAcrossFinalizeRetriesDiscardsAllLaterOutput) {
  auto* deferred = new DeferredDecoder;
  deferred->text =
      std::string(8190, 'x') + "ENDignored" + std::string(8192, 'y');
  ASSERT_NO_FATAL_FAILURE(Begin("END", deferred));
  // Supply an already-known terminal boundary, independent of any fake row.
  session_.request.completion_cause = LOOM_SERVE_TEXT_COMPLETION_TOKEN_LIMIT;
  const int32_t token = 0;
  ASSERT_NO_FATAL_FAILURE(Append(1, &token));
  EXPECT_GE(deferred->calls, 3);
  EXPECT_EQ(content_, std::string(8190, 'x'));
  EXPECT_EQ(streamed_, content_);
  EXPECT_EQ(reason_, "stop");
  EXPECT_EQ(usage_, 1u);
  EXPECT_FALSE(session_.completion.reusable);
}

TEST_F(StopSessionTest, UnmatchedPrefixFlushesAfterFinalDrain) {
  auto* deferred = new DeferredDecoder;
  deferred->text = std::string(8190, 'x') + "ENzEN";
  ASSERT_NO_FATAL_FAILURE(Begin("END", deferred));
  session_.request.completion_cause = LOOM_SERVE_TEXT_COMPLETION_TOKEN_LIMIT;
  const int32_t token = 0;
  ASSERT_NO_FATAL_FAILURE(Append(1, &token));
  EXPECT_GE(deferred->calls, 2);
  EXPECT_EQ(content_, deferred->text);
  EXPECT_EQ(streamed_, content_);
  EXPECT_EQ(reason_, "length");
}

TEST_F(StopSessionTest, ZeroProgressFinalizationGrowsWithoutSpinning) {
  auto* deferred = new DeferredDecoder;
  deferred->text = "safeENDhidden";
  deferred->minimum_capacity = 16000;
  ASSERT_NO_FATAL_FAILURE(Begin("END", deferred));
  session_.request.completion_cause = LOOM_SERVE_TEXT_COMPLETION_TOKEN_LIMIT;
  const int32_t token = 0;
  ASSERT_NO_FATAL_FAILURE(Append(1, &token));
  EXPECT_EQ(deferred->calls, 2);
  EXPECT_EQ(content_, "safe");
  EXPECT_EQ(reason_, "stop");
}

}  // namespace
