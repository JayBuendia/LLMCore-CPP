#include "llmcore/labs.hpp"

#include <stdexcept>

namespace llmcore {

std::vector<AttentionMemoryReport> compare_attention_layouts(
    const std::size_t layers, const std::size_t tokens,
    const std::size_t query_heads, const std::size_t grouped_query_kv_heads,
    const std::size_t head_dimension, const std::size_t bytes_per_element) {
  if (layers == 0 || tokens == 0 || query_heads == 0 || head_dimension == 0 ||
      bytes_per_element == 0) {
    throw std::invalid_argument("attention dimensions must be positive");
  }
  if (grouped_query_kv_heads == 0 || grouped_query_kv_heads > query_heads ||
      query_heads % grouped_query_kv_heads != 0) {
    throw std::invalid_argument("GQA KV heads must evenly divide query heads");
  }

  const auto elements_for = [&](const std::size_t kv_heads) {
    return 2ULL * static_cast<std::uint64_t>(layers) *
           static_cast<std::uint64_t>(tokens) *
           static_cast<std::uint64_t>(kv_heads) *
           static_cast<std::uint64_t>(head_dimension);
  };

  const std::uint64_t mha_elements = elements_for(query_heads);
  std::vector<AttentionMemoryReport> reports;

  const auto append = [&](const std::string &name, const std::size_t kv_heads) {
    const std::uint64_t elements = elements_for(kv_heads);
    reports.push_back(
        {name, kv_heads, elements,
         elements * static_cast<std::uint64_t>(bytes_per_element),
         static_cast<double>(elements) / static_cast<double>(mha_elements)});
  };

  append("MHA", query_heads);
  append("GQA", grouped_query_kv_heads);
  append("MQA", 1);
  return reports;
}

} // namespace llmcore
