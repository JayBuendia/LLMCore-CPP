#include "llmcore/labs.hpp"

#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

namespace {

void require(const bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_online_softmax() {
  const llmcore::Vector logits{1000.0, 1001.0, 999.0, 995.0};
  const auto online = llmcore::online_softmax(logits).probabilities;
  const auto reference = llmcore::stable_softmax(logits);
  require(std::abs(std::accumulate(online.begin(), online.end(), 0.0) - 1.0) <
              1e-12,
          "online softmax probabilities do not sum to one");
  for (std::size_t index = 0; index < online.size(); ++index) {
    require(std::abs(online[index] - reference[index]) < 1e-12,
            "online softmax differs from stable softmax");
  }
}

void test_rope() {
  const llmcore::Vector query{0.2, -0.1, 0.7, 0.3, -0.4, 0.8, 0.5, -0.2};
  const llmcore::Vector key{-0.3, 0.9, 0.1, -0.5, 0.6, 0.2, -0.7, 0.4};
  require(llmcore::rope_relative_position_error(query, key, 7, 23) < 1e-12,
          "RoPE relative-position identity failed");
}

void test_kv_cache() {
  llmcore::KVCache cache(2, 2);
  cache.append({1.0, 0.0}, {1.0, 0.0});
  cache.append({0.0, 1.0}, {0.0, 1.0});
  const auto output = cache.attend({1.0, 0.0});
  require(output.size() == 2, "KV cache returned the wrong output dimension");
  require(output[0] > output[1],
          "KV cache attention did not favor the matching key");
  require(cache.tokens() == 2, "KV cache token count is incorrect");
  require(cache.memory_bytes() == 2 * 4 * sizeof(double),
          "KV cache byte count is incorrect");
}

void test_attention_layouts() {
  const auto reports = llmcore::compare_attention_layouts(32, 4096, 32, 8, 128);
  require(reports.size() == 3,
          "attention comparison should report three layouts");
  require(std::abs(reports[1].relative_to_mha - 0.25) < 1e-12,
          "GQA memory ratio is incorrect");
  require(std::abs(reports[2].relative_to_mha - 1.0 / 32.0) < 1e-12,
          "MQA memory ratio is incorrect");
}

void test_speculative_decoding() {
  const llmcore::Vector target{0.55, 0.30, 0.10, 0.05};
  const llmcore::Vector draft{0.40, 0.40, 0.15, 0.05};
  const auto result =
      llmcore::simulate_speculative_step(target, draft, 150000, 19);
  require(result.total_variation_distance < 0.01,
          "speculative correction did not recover the target distribution");
  require(result.acceptance_rate > 0.75 && result.acceptance_rate < 0.90,
          "speculative acceptance rate is outside the expected range");
}

void test_gemm() {
  const auto lhs = llmcore::deterministic_matrix(17, 13, 3);
  const auto rhs = llmcore::deterministic_matrix(13, 11, 5);
  const auto naive = llmcore::matmul_naive(lhs, rhs);
  const auto tiled = llmcore::matmul_tiled(lhs, rhs, 4);
  require(llmcore::max_abs_difference(naive, tiled) < 1e-10,
          "tiled GEMM differs from the reference implementation");
}

} // namespace

int main() {
  try {
    test_online_softmax();
    test_rope();
    test_kv_cache();
    test_attention_layouts();
    test_speculative_decoding();
    test_gemm();
    std::cout << "[pass] all LLMCore.cpp experiments validated\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "[fail] " << error.what() << '\n';
    return 1;
  }
}
