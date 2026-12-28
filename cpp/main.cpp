// C++ port of python/third-draft/main.ipynb
//
// Usage: ./main [seed]
// Writes losses.csv and s_curves.csv to the current directory; plot them with plot.py.

#include "bayesianPolynomialRegression.h"
#include "logSimulator.h"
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
    const Range kP_range = {0.5, 7.0};
    const Range kI_range = {0, 0.3};   // (0,0.4) # (0, 0.2)
    const Range kD_range = {0, 0.55};  // (0,1.6) # (0, 0.8)

    const Range diameter_range = {0.2, 0.5};        // (0.2, 0.5)
    const Range length_range = {4, 5.5};            // (3, 6)
    const Range conveyor_speed_range = {0.5, 1.5};  // (1, 2) # m/s
    const Range target_angle_range = {0, 180};      // (0, 180)

    // dimension of parameters
    constexpr int dim = 7;
    constexpr int context_dim = 4;
    const int num_param = static_cast<int>(get_poly_terms(VectorXd::Ones(dim), max_deg).size());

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
    master_surrogate.add_surrogate(VectorXd::Zero(num_param), 0.1 * MatrixXd::Identity(num_param, num_param), 1);
    master_surrogate.add_surrogate(VectorXd::Zero(num_param), 0.1 * MatrixXd::Identity(num_param, num_param), 0);

    LogTurner logTurner(diameter_range, length_range, conveyor_speed_range, target_angle_range, dt, 5, 0.06);

    auto current_context = [&logTurner]() {
        VectorXd context(4);
        context << logTurner.log.diameter, logTurner.log.length, logTurner.conveyor_speed, logTurner.target_angle;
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
        VectorXd y3 = VectorXd::Zero(batch_size);

        for (int log = 0; log < batch_size; ++log) {
            logTurner.generate_log();
            auto [kP, kI, kD] = acquisition_function(master_surrogate, current_context(), kP_range, kI_range, kD_range);

            double integral = 0;
            int num_crossings = 0;
            bool has_crossed = false;
            bool logEnded = false;
            double rotationError = 0;
            double current_error = logTurner.log.getRotationError(logTurner.target_angle);
            while (!logEnded) {
                std::tie(logEnded, rotationError) = logTurner.turn_log_one_frame(kP, kI, kD);

                if (current_error * rotationError < 0) {
                    if (!has_crossed) num_crossings += 1;
                    has_crossed = true;
                }

                if (has_crossed) integral += std::abs(rotationError) * dt;

                current_error = rotationError;
            }

            rotation_errors.push_back(rotationError);
            integrals.push_back(integral);
            crossings.push_back(num_crossings);

            x(log, 0) = kP;
            x(log, 1) = kI;
            x(log, 2) = kD;
            x(log, 3) = logTurner.log.diameter;
            x(log, 4) = logTurner.log.length;
            x(log, 5) = logTurner.conveyor_speed;
            x(log, 6) = logTurner.target_angle;

            y1(log) = std::abs(rotationError);
            y2(log) = std::abs(integral);
            y3(log) = num_crossings;
        }

        if (batch < num_batches - 1) {
            std::cout << "Updating for batch  " << batch << "\n";
            master_surrogate.update_posteriors(x, {y1, y2, y3});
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
        for (size_t i = 0; i < rotation_errors.size(); ++i)
            losses << rotation_errors[i] << "," << integrals[i] << "," << crossings[i] << "\n";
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

        logTurner.generate_log();
        auto [kP, kI, kD] = acquisition_function(master_surrogate, current_context(), kP_range, kI_range, kD_range);
        bool logEnded = false;
        double rotationError = 0;
        while (!logEnded) {
            std::tie(logEnded, rotationError) = logTurner.turn_log_one_frame(kP, kI, kD);
            angles.push_back(rotationError);
        }

        for (size_t frame = 0; frame < angles.size(); ++frame)
            s_curves << i << "," << frame << "," << angles[frame] << "\n";

        std::cout << "rotation error: " << angles.back() << "\n";
        std::cout << "parameter choice:  " << kP << " " << kI << " " << kD << "\n";
        std::cout << "context:  diameter= " << logTurner.log.diameter << " length= " << logTurner.log.length
                  << " conveyor speed= " << logTurner.conveyor_speed << " target angle= " << logTurner.target_angle
                  << "\n\n";
    }

    return 0;
}
