#include "llmcore/labs.hpp"

#include <cmath>
#include <stdexcept>

namespace llmcore {

Vector apply_rope(const Vector &input, const std::size_t position,
                  const double base) {
  if (input.empty() || input.size() % 2 != 0) {
    throw std::invalid_argument(
        "RoPE requires a non-empty vector with even dimension");
  }
  if (base <= 1.0) {
    throw std::invalid_argument("RoPE base must be greater than one");
  }

  Vector rotated(input.size());
  const double dimension = static_cast<double>(input.size());

  for (std::size_t pair = 0; pair < input.size() / 2; ++pair) {
    const double exponent = -2.0 * static_cast<double>(pair) / dimension;
    const double angle =
        static_cast<double>(position) * std::pow(base, exponent);
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const std::size_t even = 2 * pair;
    const std::size_t odd = even + 1;

    rotated[even] = input[even] * cosine - input[odd] * sine;
    rotated[odd] = input[even] * sine + input[odd] * cosine;
  }
  return rotated;
}

double dot(const Vector &lhs, const Vector &rhs) {
  if (lhs.size() != rhs.size()) {
    throw std::invalid_argument("dot product dimensions must match");
  }

  double result = 0.0;
  for (std::size_t index = 0; index < lhs.size(); ++index) {
    result += lhs[index] * rhs[index];
  }
  return result;
}

double rope_relative_position_error(const Vector &query, const Vector &key,
                                    const std::size_t query_position,
                                    const std::size_t key_position,
                                    const double base) {
  if (key_position < query_position) {
    throw std::invalid_argument(
        "this demo expects key_position >= query_position");
  }

  const double absolute_score = dot(apply_rope(query, query_position, base),
                                    apply_rope(key, key_position, base));
  const double relative_score =
      dot(query, apply_rope(key, key_position - query_position, base));
  return std::abs(absolute_score - relative_score);
}

} // namespace llmcore
