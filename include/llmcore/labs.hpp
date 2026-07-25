#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llmcore {

using Vector = std::vector<double>;

struct OnlineSoftmaxResult {
  double running_max{};
  double normalizer{};
  Vector probabilities;
};

Vector stable_softmax(const Vector &logits);
OnlineSoftmaxResult online_softmax(const Vector &logits);

Vector apply_rope(const Vector &input, std::size_t position,
                  double base = 10000.0);
double dot(const Vector &lhs, const Vector &rhs);
double rope_relative_position_error(const Vector &query, const Vector &key,
                                    std::size_t query_position,
                                    std::size_t key_position,
                                    double base = 10000.0);

class KVCache {
public:
  KVCache(std::size_t key_dimension, std::size_t value_dimension);

  void append(Vector key, Vector value);
  [[nodiscard]] Vector attend(const Vector &query) const;
  [[nodiscard]] std::size_t tokens() const noexcept;
  [[nodiscard]] std::size_t memory_bytes() const noexcept;

private:
  std::size_t key_dimension_;
  std::size_t value_dimension_;
  std::vector<Vector> keys_;
  std::vector<Vector> values_;
};

struct AttentionMemoryReport {
  std::string name;
  std::size_t kv_heads{};
  std::uint64_t elements{};
  std::uint64_t bytes{};
  double relative_to_mha{};
};

std::vector<AttentionMemoryReport> compare_attention_layouts(
    std::size_t layers, std::size_t tokens, std::size_t query_heads,
    std::size_t grouped_query_kv_heads, std::size_t head_dimension,
    std::size_t bytes_per_element = 2);

struct SpeculativeResult {
  double acceptance_rate{};
  Vector empirical_distribution;
  double total_variation_distance{};
};

SpeculativeResult simulate_speculative_step(const Vector &target_distribution,
                                            const Vector &draft_distribution,
                                            std::size_t trials,
                                            std::uint64_t seed = 7);

struct Matrix {
  std::size_t rows{};
  std::size_t columns{};
  Vector values;

  Matrix() = default;
  Matrix(std::size_t row_count, std::size_t column_count);

  double &operator()(std::size_t row, std::size_t column);
  const double &operator()(std::size_t row, std::size_t column) const;
};

Matrix deterministic_matrix(std::size_t rows, std::size_t columns,
                            std::uint64_t seed);
Matrix matmul_naive(const Matrix &lhs, const Matrix &rhs);
Matrix matmul_tiled(const Matrix &lhs, const Matrix &rhs,
                    std::size_t tile_size = 32);
double max_abs_difference(const Matrix &lhs, const Matrix &rhs);
double checksum(const Matrix &matrix);

} // namespace llmcore
