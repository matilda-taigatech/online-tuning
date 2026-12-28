from collections import deque

import numpy as np


class Log:
    def __init__(self, diameter_range, length_range):
        self.maxAcc = 800       # deg/s^2, no slip seen in data, so this should not bind

        self.diameter = np.random.uniform(diameter_range[0], diameter_range[1])
        self.length = np.random.uniform(length_range[0], length_range[1])
        self.angle = 0
        self.angularVelocity = 0
        self.traveledDistance = 0

    def turn(self, logTurnerAngularVelocity, dt, conveyorSpeed):
        angularAcceleration = np.max([np.min([(logTurnerAngularVelocity - self.angularVelocity)/dt, self.maxAcc]), -self.maxAcc])
        self.angularVelocity += angularAcceleration*dt
        self.angle += self.angularVelocity*dt
        self.traveledDistance += conveyorSpeed*dt

        if self.traveledDistance >= self.length:
            return True
        else:
            return False

    def getRotationError(self, goalAngle):
        return goalAngle - self.angle

class LogTurner:
    def __init__(self, diameter_range, length_range, conveyor_speed_range, angle_range, dt, dead_time_frames=0, per_frame_jitter_stddev=0.0):
        # Constants fitted to the recorded data in data/ (gains in the same units: python/extractLogData.py)
        self.K = 0.53               # deg*m/s per signal unit: log angular velocity = K*signal/diameter
        self.maxSignal = 100        # controller output is clamped to +/-100
        self.maxSignalRate = 280    # signal units/s, rate limit of the roller speed (3.5 units per frame)
        self.maxAcc = self.K*self.maxSignalRate     # deg*m/s^2, divided by log diameter -> deg/s^2 (~440 at d=0.34)
        self.maxVel = self.K*self.maxSignal         # deg*m/s, divided by log diameter -> deg/s (~156 at d=0.34)

        # Number of frames between the controller computing a signal and the rollers acting on it
        # (~5-6 frames on the real machine, excluding camera latency)
        self.dead_time_frames = dead_time_frames
        self.per_frame_jitter_stddev = per_frame_jitter_stddev

        self.diameter_range = diameter_range
        self.length_range = length_range
        self.conveyor_speed_range = conveyor_speed_range
        self.target_angle_range = angle_range
        self.dt = dt

        self.log = Log((0,0), (0,0))

    def generate_log(self):
        self.log = Log(self.diameter_range, self.length_range)
        # self.target_angle = np.random.uniform(-180, 180)
        self.target_angle = np.random.uniform(self.target_angle_range[0], self.target_angle_range[1])
        self.conveyor_speed = np.random.uniform(self.conveyor_speed_range[0], self.conveyor_speed_range[1])
        
        self.P = self.target_angle
        self.I = 0
        self.D = 0

        self.angularVelocity = 0
        self.signal_buffer = deque([0.0]*self.dead_time_frames)

    def turn_log_one_frame(self, kP, kI, kD):
        signal = np.max([np.min([self.P*kP + self.I*kI + self.D*kD, self.maxSignal]), -self.maxSignal])

        # Dead time: act on the signal computed dead_time_frames frames ago
        self.signal_buffer.append(signal)
        signal = self.signal_buffer.popleft()

        if np.abs(self.log.getRotationError(self.target_angle)) < 2.0:
            signal = signal/5

        maxAcc = self.maxAcc/self.log.diameter
        angularAcceleration = np.max([np.min([(self.K*signal/self.log.diameter - self.angularVelocity)/self.dt, maxAcc]), -maxAcc])
        self.angularVelocity += angularAcceleration*self.dt
        logEnded = self.log.turn(self.angularVelocity, self.dt, self.conveyor_speed)

        rotationError = self.log.getRotationError(self.target_angle) + np.random.normal(0, self.per_frame_jitter_stddev)
        
        self.D = (rotationError - self.P)/self.dt
        self.I += rotationError*self.dt
        self.P = rotationError

        return logEnded, rotationError
