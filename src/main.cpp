#include "llmcore/labs.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void print_vector(const llmcore::Vector &values) {
  std::cout << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      std::cout << ", ";
    }
    std::cout << std::fixed << std::setprecision(5) << values[index];
  }
  std::cout << ']';
}

void demo_softmax() {
  const llmcore::Vector logits{1000.0, 1001.0, 999.0, 995.0};
  const auto online = llmcore::online_softmax(logits);
  const auto reference = llmcore::stable_softmax(logits);

  double difference = 0.0;
  for (std::size_t index = 0; index < online.probabilities.size(); ++index) {
    difference = std::max(
        difference, std::abs(online.probabilities[index] - reference[index]));
  }

  std::cout << "\n[Online Softmax]\n  probabilities = ";
  print_vector(online.probabilities);
  std::cout << "\n  max error     = " << std::scientific << difference << '\n';
}

void demo_rope() {
  const llmcore::Vector query{0.2, -0.1, 0.7, 0.3, -0.4, 0.8, 0.5, -0.2};
  const llmcore::Vector key{-0.3, 0.9, 0.1, -0.5, 0.6, 0.2, -0.7, 0.4};
  const double error = llmcore::rope_relative_position_error(query, key, 7, 23);

  std::cout << "\n[RoPE]\n"
            << "  q@7 dot k@23 == q@0 dot k@16\n"
            << "  relative-position error = " << std::scientific << error
            << '\n';
}

void demo_kv_cache() {
  llmcore::KVCache cache(4, 3);
  cache.append({1.0, 0.1, 0.0, 0.2}, {1.0, 0.0, 0.0});
  cache.append({0.2, 1.0, 0.1, 0.0}, {0.0, 1.0, 0.0});
  cache.append({0.8, 0.1, 0.3, 0.2}, {0.0, 0.0, 1.0});
  const auto context = cache.attend({0.9, 0.0, 0.2, 0.1});

  std::cout << "\n[KV Cache]\n"
            << "  cached tokens = " << cache.tokens() << "\n  context       = ";
  print_vector(context);
  std::cout << "\n  demo bytes    = " << cache.memory_bytes() << '\n';
}

void demo_attention_layouts() {
  const auto reports = llmcore::compare_attention_layouts(32, 4096, 32, 8, 128);
  std::cout << "\n[MHA vs GQA vs MQA]\n";
  for (const auto &report : reports) {
    const double gibibytes =
        static_cast<double>(report.bytes) / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  " << std::setw(3) << report.name
              << ": kv_heads=" << std::setw(2) << report.kv_heads
              << ", cache=" << std::fixed << std::setprecision(3) << gibibytes
              << " GiB, ratio=" << report.relative_to_mha << "x\n";
  }
}

void demo_speculative() {
  const llmcore::Vector target{0.55, 0.30, 0.10, 0.05};
  const llmcore::Vector draft{0.40, 0.40, 0.15, 0.05};
  const auto result = llmcore::simulate_speculative_step(target, draft, 100000);

  std::cout << "\n[Speculative Decoding]\n"
            << "  empirical target = ";
  print_vector(result.empirical_distribution);
  std::cout << "\n  acceptance rate  = " << std::fixed << std::setprecision(4)
            << result.acceptance_rate
            << "\n  total variation  = " << result.total_variation_distance
            << '\n';
}

void demo_gemm() {
  const auto lhs = llmcore::deterministic_matrix(128, 128, 11);
  const auto rhs = llmcore::deterministic_matrix(128, 128, 29);

  const auto naive_start = Clock::now();
  const auto naive = llmcore::matmul_naive(lhs, rhs);
  const auto naive_end = Clock::now();
  const auto tiled = llmcore::matmul_tiled(lhs, rhs, 32);
  const auto tiled_end = Clock::now();

  const auto naive_ms =
      std::chrono::duration<double, std::milli>(naive_end - naive_start)
          .count();
  const auto tiled_ms =
      std::chrono::duration<double, std::milli>(tiled_end - naive_end).count();

  std::cout << "\n[Tiled GEMM]\n"
            << "  naive time   = " << std::fixed << std::setprecision(3)
            << naive_ms << " ms\n  tiled time   = " << tiled_ms
            << " ms\n  max error    = " << std::scientific
            << llmcore::max_abs_difference(naive, tiled)
            << "\n  checksum     = " << llmcore::checksum(tiled) << '\n';
}

void print_help(const char *program) {
  std::cout << "LLMCore.cpp - runnable C++ experiments for LLM systems\n\n"
            << "Usage: " << program
            << " [all|softmax|rope|kv-cache|attention|speculative|gemm]\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string command = argc > 1 ? argv[1] : "all";
    if (command == "all" || command == "softmax")
      demo_softmax();
    if (command == "all" || command == "rope")
      demo_rope();
    if (command == "all" || command == "kv-cache")
      demo_kv_cache();
    if (command == "all" || command == "attention")
      demo_attention_layouts();
    if (command == "all" || command == "speculative")
      demo_speculative();
    if (command == "all" || command == "gemm")
      demo_gemm();

    const std::vector<std::string> valid{"all",      "softmax",   "rope",
                                         "kv-cache", "attention", "speculative",
                                         "gemm"};
    bool recognized = false;
    for (const auto &candidate : valid) {
      recognized = recognized || command == candidate;
    }
    if (!recognized) {
      print_help(argv[0]);
      return 1;
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
