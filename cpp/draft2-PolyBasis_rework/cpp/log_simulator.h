#pragma once

// C++ port of python/third-draft/logSimulator.py

#include <deque>
#include <utility>

using Range = std::pair<double, double>;

class Log {
public:
    Log(Range diameter_range, Range length_range);

    // Returns true once the log has travelled its full length.
    bool turn(double log_turner_angular_velocity, double dt, double conveyor_speed);
    double get_rotation_error(double goal_angle) const;

    double diameter;
    double length;
    double angle;
    double traveled_distance;
};

class LogTurner {
public:
    LogTurner(Range diameter_range, Range length_range, Range conveyor_speed_range, Range angle_range, double dt,
              int dead_time_frames = 0, double per_frame_jitter_stddev = 0.0);

    void generate_log();
    // Returns (log_ended, rotation_error).
    std::pair<bool, double> turn_log_one_frame(double k_p, double k_i, double k_d);

    // Constants fitted to the recorded data in data/ (gains in the same units: python/extractLogData.py)
    double gain;             // deg*m/s per signal unit: log angular velocity = gain*signal/diameter
    double max_signal;       // controller output is clamped to +/-100
    double max_signal_rate;  // signal units/s, rate limit of the roller speed (3.5 units per frame)
    double max_acc;          // deg*m/s^2, divided by log diameter -> deg/s^2 (~440 at d=0.34)

    // Number of frames between the controller computing a signal and the rollers acting on it
    // (~5-6 frames on the real machine, excluding camera latency)
    int dead_time_frames;
    double per_frame_jitter_stddev;

    Range diameter_range;
    Range length_range;
    Range conveyor_speed_range;
    Range target_angle_range;
    double dt;

    Log log;

    double target_angle = 0.0;
    double conveyor_speed = 0.0;
    double p_error = 0.0;
    double i_error = 0.0;
    double d_error = 0.0;
    double angular_velocity = 0.0;
    std::deque<double> signal_buffer;
};
