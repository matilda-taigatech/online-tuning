#pragma once

// C++ port of python/third-draft/logSimulator.py

#include <deque>
#include <utility>

using Range = std::pair<double, double>;

class Log {
public:
    Log(Range diameter_range, Range length_range);

    // Returns true once the log has travelled its full length.
    bool turn(double logTurnerAngularVelocity, double dt, double conveyorSpeed);
    double getRotationError(double goalAngle) const;

    double maxAcc;  // deg/s^2, no slip seen in data, so this should not bind

    double diameter;
    double length;
    double angle;
    double angularVelocity;
    double traveledDistance;
};

class LogTurner {
public:
    LogTurner(Range diameter_range, Range length_range, Range conveyor_speed_range, Range angle_range, double dt,
              int dead_time_frames = 0, double per_frame_jitter_stddev = 0.0);

    void generate_log();
    // Returns (logEnded, rotationError).
    std::pair<bool, double> turn_log_one_frame(double kP, double kI, double kD);

    // Constants fitted to the recorded data in data/ (gains in the same units: python/extractLogData.py)
    double K;            // deg*m/s per signal unit: log angular velocity = K*signal/diameter
    double maxSignal;    // controller output is clamped to +/-100
    double maxSignalRate;  // signal units/s, rate limit of the roller speed (3.5 units per frame)
    double maxAcc;       // deg*m/s^2, divided by log diameter -> deg/s^2 (~440 at d=0.34)
    double maxVel;       // deg*m/s, divided by log diameter -> deg/s (~156 at d=0.34)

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
    double P = 0.0;
    double I = 0.0;
    double D = 0.0;
    double angularVelocity = 0.0;
    std::deque<double> signal_buffer;
};
