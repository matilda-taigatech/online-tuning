#include "log_simulator.h"

#include "random.h"

#include <algorithm>

// ---------------------------------------------------------------------------
// Log
// ---------------------------------------------------------------------------

Log::Log(Range diameter_range, Range length_range)
    : diameter(rng::uniform(diameter_range.first, diameter_range.second)),
      length(rng::uniform(length_range.first, length_range.second)),
      angle(0),
      traveled_distance(0) {}

bool Log::turn(double log_turner_angular_velocity, double dt, double conveyor_speed) {
    // No slip seen in data, so the log turns at the speed the rollers drive it
    angle += log_turner_angular_velocity * dt;
    traveled_distance += conveyor_speed * dt;

    return traveled_distance >= length;
}

double Log::get_rotation_error(double goal_angle) const { return goal_angle - angle; }

// ---------------------------------------------------------------------------
// LogTurner
// ---------------------------------------------------------------------------

LogTurner::LogTurner(Range diameter_range, Range length_range, Range conveyor_speed_range, Range angle_range,
                     double dt, int dead_time_frames, double per_frame_jitter_stddev)
    : gain(0.53),
      max_signal(100),
      max_signal_rate(280),
      max_acc(gain * max_signal_rate),
      dead_time_frames(dead_time_frames),
      per_frame_jitter_stddev(per_frame_jitter_stddev),
      diameter_range(diameter_range),
      length_range(length_range),
      conveyor_speed_range(conveyor_speed_range),
      target_angle_range(angle_range),
      dt(dt),
      log({0, 0}, {0, 0}) {}

void LogTurner::generate_log() {
    log = Log(diameter_range, length_range);
    target_angle = rng::uniform(target_angle_range.first, target_angle_range.second);
    conveyor_speed = rng::uniform(conveyor_speed_range.first, conveyor_speed_range.second);

    p_error = target_angle;
    i_error = 0;
    d_error = 0;

    angular_velocity = 0;
    signal_buffer.assign(dead_time_frames, 0.0);
}

std::pair<bool, double> LogTurner::turn_log_one_frame(double k_p, double k_i, double k_d) {
    double signal = std::clamp(p_error * k_p + i_error * k_i + d_error * k_d, -max_signal, max_signal);

    // Dead time: act on the signal computed dead_time_frames frames ago
    signal_buffer.push_back(signal);
    signal = signal_buffer.front();
    signal_buffer.pop_front();

    if (std::abs(log.get_rotation_error(target_angle)) < 2.0) {
        signal = signal / 5;
    } 

    const double max_acc_log = max_acc / log.diameter;
    double angular_acceleration =
        std::clamp((gain * signal / log.diameter - angular_velocity) / dt, -max_acc_log, max_acc_log);
    angular_velocity += angular_acceleration * dt;
    bool log_ended = log.turn(angular_velocity, dt, conveyor_speed);

    double rotation_error = log.get_rotation_error(target_angle) + rng::normal(0, per_frame_jitter_stddev);

    d_error = (rotation_error - p_error) / dt;
    i_error += rotation_error * dt;
    p_error = rotation_error;

    return {log_ended, rotation_error};
}
