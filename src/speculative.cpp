#include "llmcore/labs.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace llmcore {
namespace {

Vector normalized(Vector distribution) {
  if (distribution.empty()) {
    throw std::invalid_argument("distribution cannot be empty");
  }
  if (std::any_of(distribution.begin(), distribution.end(),
                  [](const double value) {
                    return value < 0.0 || !std::isfinite(value);
                  })) {
    throw std::invalid_argument(
        "distribution values must be finite and non-negative");
  }

  const double total =
      std::accumulate(distribution.begin(), distribution.end(), 0.0);
  if (total <= 0.0) {
    throw std::invalid_argument("distribution must contain positive mass");
  }
  for (double &value : distribution) {
    value /= total;
  }
  return distribution;
}

std::size_t sample(const Vector &distribution, std::mt19937_64 &generator) {
  std::discrete_distribution<std::size_t> categorical(distribution.begin(),
                                                      distribution.end());
  return categorical(generator);
}

} // namespace

SpeculativeResult simulate_speculative_step(const Vector &target_distribution,
                                            const Vector &draft_distribution,
                                            const std::size_t trials,
                                            const std::uint64_t seed) {
  if (target_distribution.size() != draft_distribution.size()) {
    throw std::invalid_argument("target and draft vocabularies must match");
  }
  if (trials == 0) {
    throw std::invalid_argument("simulation requires at least one trial");
  }

  const Vector target = normalized(target_distribution);
  const Vector draft = normalized(draft_distribution);
  Vector correction(target.size());
  for (std::size_t token = 0; token < target.size(); ++token) {
    correction[token] = std::max(0.0, target[token] - draft[token]);
  }
  const double correction_mass =
      std::accumulate(correction.begin(), correction.end(), 0.0);
  if (correction_mass > 0.0) {
    for (double &value : correction) {
      value /= correction_mass;
    }
  } else {
    correction = target;
  }

  std::mt19937_64 generator(seed);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::vector<std::uint64_t> counts(target.size(), 0);
  std::uint64_t accepted = 0;

  for (std::size_t trial = 0; trial < trials; ++trial) {
    const std::size_t candidate = sample(draft, generator);
    const double acceptance_probability =
        std::min(1.0, target[candidate] / draft[candidate]);

    std::size_t output = candidate;
    if (uniform(generator) <= acceptance_probability) {
      ++accepted;
    } else {
      output = sample(correction, generator);
    }
    ++counts[output];
  }

  Vector empirical(target.size());
  double total_variation = 0.0;
  for (std::size_t token = 0; token < target.size(); ++token) {
    empirical[token] =
        static_cast<double>(counts[token]) / static_cast<double>(trials);
    total_variation += std::abs(empirical[token] - target[token]);
  }

  return {static_cast<double>(accepted) / static_cast<double>(trials),
          std::move(empirical), 0.5 * total_variation};
}

} // namespace llmcore
