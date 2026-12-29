#pragma once

#include <cstdint>
#include <random>

// One global random engine for the whole program, mirroring numpy's global
// np.random state. Call sites read rng::uniform(...) like np.random.uniform(...).
namespace rng {

std::mt19937_64& engine();

// Re-seed the global engine (np.random.seed).
void seed(std::uint64_t s);

// Uniform sample in [low, high) (np.random.uniform). low == high returns low.
double uniform(double low, double high);

// Gaussian sample (np.random.normal).
double normal(double mean, double stddev);

}  // namespace rng
