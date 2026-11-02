// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/stop.h"

#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

class StopTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &output_);
  }
  void TearDown() override {
    iree_allocator_free(iree_allocator_system(), stop_);
    iree_string_builder_deinitialize(&output_);
  }
  iree_status_t Parse(const std::string& json) {
    iree_allocator_free(iree_allocator_system(), stop_);
    stop_ = nullptr;
    const auto object = "{\"value\":" + json + "}";
    return iree_json_enumerate_object_typed(
        iree_make_string_view(object.data(), object.size()),
        [](void* self, iree_string_view_t, iree_json_value_type_t type,
           iree_string_view_t value) {
          return loom_serve_text_stop_allocate(
              type, value, iree_allocator_system(),
              &static_cast<StopTest*>(self)->stop_);
        },
        this);
  }
  void Feed(const std::string& text) {
    IREE_ASSERT_OK(loom_serve_text_stop_feed(
        stop_, iree_make_string_view(text.data(), text.size()), &output_));
  }
  std::string Output() {
    const auto view = iree_string_builder_view(&output_);
    return std::string(view.data ? view.data : "", view.size);
  }
  void Flush() { IREE_ASSERT_OK(loom_serve_text_stop_flush(stop_, &output_)); }
  loom_serve_text_stop_t* stop_ = nullptr;
  iree_string_builder_t output_;
};

TEST_F(StopTest, NullAndAbsentPreserveAppendPath) {
  IREE_ASSERT_OK(Parse("null"));
  EXPECT_EQ(stop_, nullptr);
  Feed("ordinary");
  Flush();
  EXPECT_EQ(Output(), "ordinary");
  IREE_ASSERT_OK(loom_serve_text_stop_allocate(
      IREE_JSON_VALUE_TYPE_NULL, iree_string_view_empty(),
      iree_allocator_system(), &stop_));
  EXPECT_EQ(stop_, nullptr);
}

TEST_F(StopTest, RejectsMalformedPatterns) {
  for (const auto* json :
       {"\"\"", "[]", "{}", "true", "12", "[null]", "[\"a\",1]",
        "[\"a\",\"b\",\"c\",\"d\",\"e\"]", "\"\\uD800\"", "\"\\uDC00\""}) {
    SCOPED_TRACE(json);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(json));
    EXPECT_EQ(stop_, nullptr);
  }
}

TEST_F(StopTest, LengthIsDecodedBytesNotJsonLengthOrCodepoints) {
  IREE_ASSERT_OK(Parse("\"" + std::string(256, 'x') + "\""));
  EXPECT_EQ(stop_->patterns[0].length, 256u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("\"" + std::string(257, 'x') + "\""));
  std::string escaped, unicode;
  for (int i = 0; i < 128; ++i) {
    escaped += "\\u00e9";
    unicode += "\xc3\xa9";
  }
  IREE_ASSERT_OK(Parse("\"" + escaped + "\""));
  EXPECT_EQ(stop_->patterns[0].length, 256u);
  Feed("safe" + unicode);
  EXPECT_TRUE(stop_->matched);
  EXPECT_EQ(Output(), "safe");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse("\"" + escaped + "x\""));
}

TEST_F(StopTest, EscapesAndEmbeddedNulAreLiteralBytes) {
  IREE_ASSERT_OK(Parse(R"("\n\u0000END")"));
  Feed("a\n");
  EXPECT_EQ(Output(), "a");
  Feed(std::string("\0ENDignored", 11));
  EXPECT_TRUE(stop_->matched);
  EXPECT_EQ(Output(), "a");
  Flush();
  Feed("later");
  EXPECT_EQ(Output(), "a");
}

TEST_F(StopTest, HoldsOnlyPossiblePrefixAndFlushesAtNaturalEnd) {
  IREE_ASSERT_OK(Parse(R"(["END","STOP"])"));
  Feed("helloEN");
  EXPECT_EQ(Output(), "hello");
  EXPECT_EQ(stop_->pending_length, 2u);
  Feed("xE");
  EXPECT_EQ(Output(), "helloENx");
  Flush();
  EXPECT_EQ(Output(), "helloENxE");
  EXPECT_FALSE(stop_->matched);
}

TEST_F(StopTest, FirstCompletedMatchWinsAndSimultaneousMatchUsesLongest) {
  IREE_ASSERT_OK(Parse(R"(["ab","abc"])"));
  Feed("xabc");
  EXPECT_EQ(Output(), "x");
  EXPECT_TRUE(stop_->matched);
  iree_string_builder_reset(&output_);
  IREE_ASSERT_OK(Parse(R"(["abcd","bc"])"));
  Feed("abc");
  EXPECT_EQ(Output(), "a");
  EXPECT_TRUE(stop_->matched);
  iree_string_builder_reset(&output_);
  IREE_ASSERT_OK(Parse(R"(["b","ab"])"));
  Feed("zab");
  EXPECT_EQ(Output(), "z");
}

TEST_F(StopTest, MatchesAreIndependentOfEveryFragmentBoundary) {
  const std::vector<std::string> patterns = {"ababa", "END", "\xc3\xa9",
                                             "1234"};
  for (const auto& input :
       {std::string("helloENDsuffix"), std::string("abababab"),
        std::string("x\xc3\xa9rest"), std::string("12no1234suffix"),
        std::string("a12E")}) {
    // Independent nonstreaming reference: earliest ending full occurrence,
    // choosing its earliest start when several matches share that endpoint.
    size_t end = std::string::npos, begin = input.size();
    for (const auto& pattern : patterns) {
      const auto pos = input.find(pattern);
      if (pos == std::string::npos) {
        continue;
      }
      const auto candidate_end = pos + pattern.size();
      if (candidate_end < end || (candidate_end == end && pos < begin)) {
        end = candidate_end;
        begin = pos;
      }
    }
    for (size_t split = 0; split <= input.size(); ++split) {
      SCOPED_TRACE(input + " split=" + std::to_string(split));
      iree_string_builder_reset(&output_);
      IREE_ASSERT_OK(Parse(R"(["ababa","END","\u00e9","1234"])"));
      Feed(input.substr(0, split));
      Feed(input.substr(split));
      Flush();
      EXPECT_EQ(Output(), input.substr(0, begin));
      EXPECT_EQ(stop_->matched, end != std::string::npos);
    }
  }
}

TEST_F(StopTest, FourMaximumPatternsHaveBoundedPendingState) {
  std::string json = "[";
  for (int i = 0; i < 4; ++i) {
    if (i) {
      json += ',';
    }
    json += '"' + std::string(255, 'a') + char('b' + i) + '"';
  }
  json += ']';
  IREE_ASSERT_OK(Parse(json));
  for (int i = 0; i < 1024; ++i) {
    Feed("a");
    EXPECT_LE(stop_->pending_length, 255u);
  }
  Feed("dignored");
  EXPECT_TRUE(stop_->matched);
  EXPECT_EQ(Output(), std::string(1024 - 255, 'a'));
}

}  // namespace
