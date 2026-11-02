// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cerrno>

#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/stream.h"
#include "loom/serve/telemetry/latency.h"

namespace {

using loom_serve::testing::text::SourceTextServiceTest;
using NativeStream = std::unique_ptr<loom_serve_text_stream_t,
                                     decltype(&loom_serve_text_stream_close)>;

std::string String(iree_string_view_t text) {
  return std::string(text.data ? text.data : "", text.size);
}

iree_string_view_t Field(iree_string_view_t object, const char* key) {
  iree_string_view_t value = iree_string_view_empty();
  IREE_EXPECT_OK(iree_json_try_lookup_object_value(
      object, iree_make_cstring_view(key), &value));
  return value;
}

std::string Decode(iree_string_view_t text) {
  std::string decoded(text.size, '\0');
  iree_host_size_t length = 0;
  IREE_EXPECT_OK(
      iree_json_unescape_string(text, decoded.size(), decoded.data(), &length));
  decoded.resize(length);
  return decoded;
}

class StopBoundaryServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.sources.control = IREE_SV("stop_control.loom");
    options.tokenizer_path = IREE_SV("stop_tokenizer.json");
    return options;
  }
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    const auto options = ServiceOptions();
    IREE_ASSERT_OK(loom_serve_text_service_allocate(
        model_, &options, nullptr, host_allocator_, &service_));
    interface_ = loom_serve_text_service_interface(service_);
    Observe(interface_);
  }
  void TearDown() override {
    interface_.set_observer(interface_.self, {});
    loom_serve_text_service_free(service_, IREE_STATUS_OK);
    SourceTextServiceTest::TearDown();
  }
  std::string Body(const char* prompt, const char* stop, bool stream) {
    return std::string(
               R"({"model":"fixture-text","messages":[{"role":"user","content":")") +
           prompt + R"("}],"max_tokens":8,"stop":")" + stop + R"(","stream":)" +
           (stream ? "true" : "false") + "}";
  }
  bool Idle() {
    return !interface_.is_pending(interface_.self) &&
           !interface_.is_active(interface_.self) &&
           !interface_.snapshot(interface_.self).queued_requests;
  }
  void Open(const std::string& body, NativeStream* stream) {
    loom_serve_text_request_t request = {};
    iree_string_builder_initialize(host_allocator_, &request.body);
    IREE_ASSERT_OK(iree_string_builder_append_string(
        &request.body, iree_make_string_view(body.data(), body.size())));
    loom_serve_text_stream_t* raw = nullptr;
    auto status = loom_serve_text_service_try_open(service_, &request, &raw);
    iree_string_builder_deinitialize(&request.body);
    IREE_ASSERT_OK(status);
    stream->reset(raw);
    ASSERT_NE(raw, nullptr);
  }
  void Consume(const NativeStream& stream, std::string* content,
               std::string* reasoning) {
    if (const auto* block = loom_serve_text_stream_peek(stream.get())) {
      for (iree_host_size_t i = 0;
           i < loom_serve_text_stream_block_count(block); ++i) {
        const auto span = loom_serve_text_stream_block_at(block, i);
        (span.kind == LOOM_SERVE_TEXT_CHAT_OUTPUT_REASONING ? *reasoning
                                                            : *content) +=
            String(span.text);
      }
      loom_serve_text_stream_consume(stream.get());
    }
  }
  void CheckBoundary(const char* stop, const char* expected_content,
                     const char* expected_reasoning, size_t expected_calls) {
    NativeStream stream(nullptr, loom_serve_text_stream_close);
    ASSERT_NO_FATAL_FAILURE(Open(Body("a", stop, true), &stream));
    std::string content, reasoning;
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
      Consume(stream, &content, &reasoning);
      return loom_serve_text_stream_is_complete(stream.get()) && Idle();
    }));
    IREE_ASSERT_OK(loom_serve_text_stream_status(stream.get()));
    const auto* result = loom_serve_text_stream_result(stream.get());
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(content, expected_content);
    EXPECT_EQ(reasoning, expected_reasoning);
    EXPECT_EQ(String(result->content), content);
    EXPECT_EQ(String(result->reasoning), reasoning);
    EXPECT_EQ(String(result->finish_reason), "stop");
    EXPECT_EQ(result->calls->count, expected_calls);
    EXPECT_EQ(result->response.usage.output_tokens, 3u);
    if (expected_calls) {
      const auto call = loom_serve_text_tool_calls_at(result->calls, 0);
      EXPECT_EQ(String(call.name), "read");
      EXPECT_EQ(String(call.arguments), R"({"path":"value"})");
    }
    // One prompt/feedback batch finished this request. Drive more owner turns:
    // FINISHING must not turn back into another target submission.
    const auto batches = interface_.telemetry.counters->batches;
    EXPECT_EQ(batches, 1u);
    for (int i = 0; i < 16; ++i) {
      bool progress = false;
      IREE_ASSERT_OK(interface_.advance(interface_.self, 0, &progress));
      EXPECT_FALSE(interface_.is_pending(interface_.self));
      EXPECT_FALSE(interface_.is_active(interface_.self));
    }
    EXPECT_EQ(interface_.telemetry.counters->batches, batches);

    const int client = Send(Body("a", stop, false));
    loom_serve_http_connection_t* connection = nullptr;
    ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &connection));
    ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
    const auto response = Read(client);
    ASSERT_EQ(response.find("HTTP/1.1 200"), 0u) << response;
    const auto offset = response.find("\r\n\r\n");
    ASSERT_NE(offset, std::string::npos);
    const auto document = iree_make_string_view(response.data() + offset + 4,
                                                response.size() - offset - 4);
    iree_string_view_t choice;
    IREE_ASSERT_OK(iree_json_array_get(Field(document, "choices"), 0, &choice));
    const auto message = Field(choice, "message");
    EXPECT_EQ(Decode(Field(message, "content")), content);
    EXPECT_EQ(Decode(Field(message, "reasoning_content")), reasoning);
    EXPECT_EQ(Decode(Field(choice, "finish_reason")), "stop");
    EXPECT_EQ(String(Field(Field(document, "usage"), "completion_tokens")),
              "3");
    iree_host_size_t calls = 0;
    const auto tools = Field(message, "tool_calls");
    if (tools.data) {
      IREE_ASSERT_OK(iree_json_array_length(tools, &calls));
    }
    EXPECT_EQ(calls, expected_calls);
  }
  loom_serve_text_service_t* service_ = nullptr;
  loom_serve_service_t interface_ = {};
};

TEST_F(StopBoundaryServiceTest, StopInsideReasoningKeepsReasoningChannel) {
  CheckBoundary("ason", "", "re", 0);
}
TEST_F(StopBoundaryServiceTest, StopAtReasoningCloseWithholdsFraming) {
  CheckBoundary("</think>", "", "reason", 0);
}
TEST_F(StopBoundaryServiceTest, StopInsideToolMarkerNeverLeaksToolSyntax) {
  CheckBoundary("_call", "answer", "reason", 0);
}
TEST_F(StopBoundaryServiceTest, StopInsideArgumentsDropsInterruptedCall) {
  CheckBoundary("ath", "answer", "reason", 0);
}
TEST_F(StopBoundaryServiceTest,
       StopAfterCompleteCallKeepsCallAndHidesBatchTail) {
  CheckBoundary("END", "answer", "reason", 1);
}

TEST_F(StopBoundaryServiceTest,
       RejectedFeedbackTailIsNeitherSearchedNorCounted) {
  NativeStream stream(nullptr, loom_serve_text_stream_close);
  ASSERT_NO_FATAL_FAILURE(Open(Body("x", "REJECT", true), &stream));
  std::string content, reasoning;
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    Consume(stream, &content, &reasoning);
    return loom_serve_text_stream_is_complete(stream.get()) && Idle();
  }));
  IREE_ASSERT_OK(loom_serve_text_stream_status(stream.get()));
  const auto* result = loom_serve_text_stream_result(stream.get());
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(content, "safeDONEsuffix");
  EXPECT_EQ(result->response.usage.output_tokens, 4u);  // 3 committed + EOS.
  EXPECT_EQ(interface_.telemetry.counters->batches, 2u);
  EXPECT_EQ(String(result->finish_reason), "stop");
}

TEST_F(StopBoundaryServiceTest, DisconnectWhileDelimiterPrefixIsHeld) {
  const int client = Send(Body("b", "END", true));
  loom_serve_http_connection_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface_, &connection));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] {
    uint64_t outputs = 0;
    for (const auto count :
         interface_.telemetry.latency->first_output.buckets) {
      outputs += count;
    }
    return outputs == 1;
  }));
  // The maintained source published safeEN. The visible safe event proves the
  // output loan has run; EN must still be held, rather than merely not decoded.
  char bytes[4096];
  const auto count = recv(client, bytes, sizeof(bytes), MSG_DONTWAIT);
  ASSERT_GT(count, 0);
  const std::string received(bytes, count);
  EXPECT_NE(received.find(R"("content":"safe")"), std::string::npos)
      << received;
  EXPECT_EQ(received.find("safeEN"), std::string::npos);
  EXPECT_EQ(received.find("[DONE]"), std::string::npos);
  const linger reset = {1, 0};
  ASSERT_EQ(setsockopt(client, SOL_SOCKET, SO_LINGER, &reset, sizeof(reset)),
            0);
  ASSERT_EQ(close(client), 0);
  iree_notification_await(
      loom_serve_http_server_notification(server_),
      [](void* self) {
        return loom_serve_http_connection_failed(
            static_cast<loom_serve_http_connection_t*>(self));
      },
      connection, iree_infinite_timeout());
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface_, [&] { return Idle(); }));
  EXPECT_EQ(interface_.telemetry.counters->completed, 0u);
  EXPECT_EQ(interface_.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface_.telemetry.counters->failed, 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
}

}  // namespace
