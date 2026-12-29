// C++ port of python/third-draft/main.ipynb
//
// Usage: ./main [seed]
// Writes losses.csv and s_curves.csv to the current directory; plot them with plot.py.

#include "bayesian_polynomial_regression.h"
#include "log_simulator.h"
#include "random.h"

#include <Eigen/Dense>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Eigen::MatrixXd;
using Eigen::VectorXd;

int main(int argc, char** argv) {
    // Seed: from the command line, otherwise random (printed so the run can be repeated)
    const std::uint64_t seed = argc > 1 ? std::stoull(argv[1]) : std::random_device{}();
    rng::seed(seed);
    std::cout << "Seed: " << seed << "\n";

    // -----------------------------------------------------------------------
    // Constants
    // -----------------------------------------------------------------------
    constexpr double dt = 1.0 / 80;

    // Number of data points
    constexpr int num_batches = 40;
    constexpr int batch_size = 50;
    // Max degree of the polynomial
    constexpr int max_deg = 2;

    // parameter ranges
    const Range k_p_range = {0.5, 7.0};
    const Range k_i_range = {0, 0.3};   
    const Range k_d_range = {0, 0.3};  // {0, 0.55}

    const Range diameter_range = {0.2, 0.5};        
    const Range length_range = {4, 5.5};            
    const Range conveyor_speed_range = {0.5, 1.5};  // m/s
    const Range target_angle_range = {0, 180};      

    // dimension of parameters
    constexpr int dim = 7;
    constexpr int context_dim = 4;
    const int num_param = PolyBasis(dim, max_deg).size();

    // Set prior
    const MatrixXd prior_lamda = 0.1 * MatrixXd::Identity(num_param, num_param);
    VectorXd prior_mu = VectorXd::Zero(num_param);
    // prior_mu[32] = -2*6;
    // prior_mu[35] = 1;

    // -----------------------------------------------------------------------
    // Main loop
    // -----------------------------------------------------------------------
    const auto start_time = std::chrono::steady_clock::now();

    MasterSurrogate master_surrogate(dim, context_dim, max_deg);
    master_surrogate.add_surrogate(prior_mu, prior_lamda, 1);
    master_surrogate.add_surrogate(VectorXd::Zero(num_param), 0.1 * MatrixXd::Identity(num_param, num_param), 1.2);
    // master_surrogate.add_surrogate(VectorXd::Zero(num_param), 0.1 * MatrixXd::Identity(num_param, num_param), 0);

    LogTurner log_turner(diameter_range, length_range, conveyor_speed_range, target_angle_range, dt, 5, 0.06);

    auto current_context = [&log_turner]() {
        VectorXd context(4);
        context << log_turner.log.diameter, log_turner.log.length, log_turner.conveyor_speed, log_turner.target_angle;
        return context;
    };

    std::vector<double> rotation_errors;
    std::vector<double> integrals;
    std::vector<int> crossings;
    rotation_errors.reserve(num_batches * batch_size);
    integrals.reserve(num_batches * batch_size);
    crossings.reserve(num_batches * batch_size);

    for (int batch = 0; batch < num_batches; ++batch) {
        MatrixXd x = MatrixXd::Zero(batch_size, dim);
        VectorXd y1 = VectorXd::Zero(batch_size);
        VectorXd y2 = VectorXd::Zero(batch_size);
        // VectorXd y3 = VectorXd::Zero(batch_size);

        for (int log = 0; log < batch_size; ++log) {
            log_turner.generate_log();
            auto [k_p, k_i, k_d] = acquisition_function(master_surrogate, current_context(), k_p_range, k_i_range, k_d_range);

            double integral = 0;
            int num_crossings = 0;
            bool has_crossed = false;
            bool log_ended = false;
            double rotation_error = 0;
            double current_error = log_turner.log.get_rotation_error(log_turner.target_angle);
            while (!log_ended) {
                std::tie(log_ended, rotation_error) = log_turner.turn_log_one_frame(k_p, k_i, k_d);

                if (current_error * rotation_error < 0) {
                    if (has_crossed) {
                        num_crossings += 1;
                    }
                    has_crossed = true;
                }

                if (has_crossed) {
                    integral += std::abs(rotation_error) * dt;
                }

                current_error = rotation_error;
            }

            rotation_errors.push_back(rotation_error);
            integrals.push_back(integral);
            crossings.push_back(num_crossings);

            x(log, 0) = k_p;
            x(log, 1) = k_i;
            x(log, 2) = k_d;
            x(log, 3) = log_turner.log.diameter;
            x(log, 4) = log_turner.log.length;
            x(log, 5) = log_turner.conveyor_speed;
            x(log, 6) = log_turner.target_angle;

            y1(log) = std::abs(rotation_error);
            y2(log) = std::abs(integral);
            // y3(log) = num_crossings*num_crossings;
        }

        if (batch < num_batches - 1) {
            std::cout << "Updating for batch  " << batch << "\n";
            // master_surrogate.update_posteriors(x, {y1, y2, y3});
            master_surrogate.update_posteriors(x, {y1, y2});
        }
    }

    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();

    // -----------------------------------------------------------------------
    // Stats for the last batch (np.mean / np.std, population stddev)
    // -----------------------------------------------------------------------
    const Eigen::Map<const VectorXd> last(rotation_errors.data() + rotation_errors.size() - batch_size, batch_size);
    const double mean = last.mean();
    const double stddev = std::sqrt((last.array() - mean).square().mean());

    std::cout << "Stats for last  " << batch_size << "  logs:\n";
    std::cout << "Mean:  " << mean << "\n";
    std::cout << "Stddev:  " << stddev << "\n";
    std::cout << "Main loop time: " << elapsed << " s\n\n";

    {
        std::ofstream losses("losses.csv");
        losses << "rotation_error,integral,crossings\n";
        losses.precision(17);
        for (size_t i = 0; i < rotation_errors.size(); ++i) {
            losses << rotation_errors[i] << "," << integrals[i] << "," << crossings[i] << "\n";
        }
    }

    // -----------------------------------------------------------------------
    // Example S-curves
    // -----------------------------------------------------------------------
    std::ofstream s_curves("s_curves.csv");
    s_curves << "log,frame,rotation_error\n";
    s_curves.precision(17);

    for (int i = 0; i < 5; ++i) {
        std::cout << "Log " << i << "\n";
        std::vector<double> angles;

        log_turner.generate_log();
        auto [k_p, k_i, k_d] = acquisition_function(master_surrogate, current_context(), k_p_range, k_i_range, k_d_range);
        bool log_ended = false;
        double rotation_error = 0;
        while (!log_ended) {
            std::tie(log_ended, rotation_error) = log_turner.turn_log_one_frame(k_p, k_i, k_d);
            angles.push_back(rotation_error);
        }

        for (size_t frame = 0; frame < angles.size(); ++frame) {
            s_curves << i << "," << frame << "," << angles[frame] << "\n";
        }

        std::cout << "rotation error: " << angles.back() << "\n";
        std::cout << "parameter choice:  " << k_p << " " << k_i << " " << k_d << "\n";
        std::cout << "context:  diameter= " << log_turner.log.diameter << " length= " << log_turner.log.length
                  << " conveyor speed= " << log_turner.conveyor_speed << " target angle= " << log_turner.target_angle
                  << "\n\n";
    }

    return 0;
}
