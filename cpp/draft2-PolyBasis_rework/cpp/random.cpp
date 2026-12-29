#include "random.h"

namespace rng {

std::mt19937_64& engine() {
    static std::mt19937_64 eng{std::random_device{}()};
    return eng;
}

void seed(std::uint64_t s) { engine().seed(s); }

double uniform(double low, double high) {
    if (low == high) {
        return low;
    }
    return std::uniform_real_distribution<double>(low, high)(engine());
}

double normal(double mean, double stddev) {
    if (stddev == 0.0) {
        return mean;
    }
    return std::normal_distribution<double>(mean, stddev)(engine());
}

}  // namespace rng
