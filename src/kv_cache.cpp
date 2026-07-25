#include "llmcore/labs.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace llmcore {

KVCache::KVCache(const std::size_t key_dimension,
                 const std::size_t value_dimension)
    : key_dimension_(key_dimension), value_dimension_(value_dimension) {
  if (key_dimension == 0 || value_dimension == 0) {
    throw std::invalid_argument("KV cache dimensions must be positive");
  }
}

void KVCache::append(Vector key, Vector value) {
  if (key.size() != key_dimension_ || value.size() != value_dimension_) {
    throw std::invalid_argument("KV cache entry has an unexpected dimension");
  }
  keys_.push_back(std::move(key));
  values_.push_back(std::move(value));
}

Vector KVCache::attend(const Vector &query) const {
  if (query.size() != key_dimension_) {
    throw std::invalid_argument("query dimension does not match cached keys");
  }
  if (keys_.empty()) {
    throw std::logic_error("cannot attend over an empty KV cache");
  }

  Vector scores(keys_.size());
  const double scale = 1.0 / std::sqrt(static_cast<double>(key_dimension_));
  for (std::size_t token = 0; token < keys_.size(); ++token) {
    scores[token] = dot(query, keys_[token]) * scale;
  }

  const Vector weights = online_softmax(scores).probabilities;
  Vector output(value_dimension_, 0.0);
  for (std::size_t token = 0; token < values_.size(); ++token) {
    for (std::size_t channel = 0; channel < value_dimension_; ++channel) {
      output[channel] += weights[token] * values_[token][channel];
    }
  }
  return output;
}

std::size_t KVCache::tokens() const noexcept { return keys_.size(); }

std::size_t KVCache::memory_bytes() const noexcept {
  return tokens() * (key_dimension_ + value_dimension_) * sizeof(double);
}

} // namespace llmcore
