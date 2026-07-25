#include "llmcore/labs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace llmcore {

Vector stable_softmax(const Vector &logits) {
  if (logits.empty()) {
    throw std::invalid_argument("softmax requires at least one logit");
  }

  const double maximum = *std::max_element(logits.begin(), logits.end());
  Vector probabilities(logits.size());
  double normalizer = 0.0;

  for (std::size_t index = 0; index < logits.size(); ++index) {
    probabilities[index] = std::exp(logits[index] - maximum);
    normalizer += probabilities[index];
  }

  for (double &probability : probabilities) {
    probability /= normalizer;
  }
  return probabilities;
}

OnlineSoftmaxResult online_softmax(const Vector &logits) {
  if (logits.empty()) {
    throw std::invalid_argument("online softmax requires at least one logit");
  }

  double running_max = -std::numeric_limits<double>::infinity();
  double normalizer = 0.0;

  for (const double logit : logits) {
    const double next_max = std::max(running_max, logit);
    normalizer = normalizer * std::exp(running_max - next_max) +
                 std::exp(logit - next_max);
    running_max = next_max;
  }

  Vector probabilities(logits.size());
  for (std::size_t index = 0; index < logits.size(); ++index) {
    probabilities[index] = std::exp(logits[index] - running_max) / normalizer;
  }

  return {running_max, normalizer, std::move(probabilities)};
}

} // namespace llmcore
