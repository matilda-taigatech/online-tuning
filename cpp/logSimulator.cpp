#include "logSimulator.h"

#include "random.h"

#include <algorithm>

// ---------------------------------------------------------------------------
// Log
// ---------------------------------------------------------------------------

Log::Log(Range diameter_range, Range length_range)
    : maxAcc(800),
      diameter(rng::uniform(diameter_range.first, diameter_range.second)),
      length(rng::uniform(length_range.first, length_range.second)),
      angle(0),
      angularVelocity(0),
      traveledDistance(0) {}

bool Log::turn(double logTurnerAngularVelocity, double dt, double conveyorSpeed) {
    double angularAcceleration = std::clamp((logTurnerAngularVelocity - angularVelocity) / dt, -maxAcc, maxAcc);
    angularVelocity += angularAcceleration * dt;
    angle += angularVelocity * dt;
    traveledDistance += conveyorSpeed * dt;

    return traveledDistance >= length;
}

double Log::getRotationError(double goalAngle) const { return goalAngle - angle; }

// ---------------------------------------------------------------------------
// LogTurner
// ---------------------------------------------------------------------------

LogTurner::LogTurner(Range diameter_range, Range length_range, Range conveyor_speed_range, Range angle_range,
                     double dt, int dead_time_frames, double per_frame_jitter_stddev)
    : K(0.53),
      maxSignal(100),
      maxSignalRate(280),
      maxAcc(K * maxSignalRate),
      maxVel(K * maxSignal),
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

    P = target_angle;
    I = 0;
    D = 0;

    angularVelocity = 0;
    signal_buffer.assign(dead_time_frames, 0.0);
}

std::pair<bool, double> LogTurner::turn_log_one_frame(double kP, double kI, double kD) {
    double signal = std::clamp(P * kP + I * kI + D * kD, -maxSignal, maxSignal);

    // Dead time: act on the signal computed dead_time_frames frames ago
    signal_buffer.push_back(signal);
    signal = signal_buffer.front();
    signal_buffer.pop_front();

    if (std::abs(log.getRotationError(target_angle)) < 2.0) {
        signal = signal / 5;
    } 

    const double maxAccLog = maxAcc / log.diameter;
    double angularAcceleration =
        std::clamp((K * signal / log.diameter - angularVelocity) / dt, -maxAccLog, maxAccLog);
    angularVelocity += angularAcceleration * dt;
    bool logEnded = log.turn(angularVelocity, dt, conveyor_speed);

    double rotationError = log.getRotationError(target_angle) + rng::normal(0, per_frame_jitter_stddev);

    D = (rotationError - P) / dt;
    I += rotationError * dt;
    P = rotationError;

    return {logEnded, rotationError};
}
