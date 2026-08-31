"""
training/crosshair.py
======================
Rate-model crosshair physics. Stick input is treated as an ACCELERATION
command, not a direct position or velocity command:

    velocity += stick_value * ACCEL_GAIN * dt      (integrate accel -> velocity)
    velocity *= (1 - DAMPING * dt)                  (light drag, bleeds off
                                                       residual velocity slowly)
    position += velocity * dt                       (integrate velocity -> pos)

This means centering the stick does NOT instantly stop the crosshair —
existing velocity has to be actively countered with opposite stick input,
same as real acro/rate-mode quad flying (a roll/pitch stick commands a rate,
not a position; momentum persists until countered). This is what makes the
drill train anticipation and lead-correction rather than simple point-and-
hold tracking.

Position is clamped to the drill window's normalised bounds (-1..1); hitting
a wall zeros the velocity component pushing into that wall, so the pilot
has to fly back out rather than pinning against the edge.
"""

from dataclasses import dataclass, field


@dataclass
class Crosshair:
    accel_gain: float
    damping: float
    bounds: float = 1.0          # normalised half-extent, i.e. valid range is -bounds..+bounds
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0

    def reset(self):
        self.x = self.y = self.vx = self.vy = 0.0

    def update(self, dt: float, input_x: float, input_y: float):
        """
        input_x / input_y: signed stick deflection in -1..1, already
        centred (e.g. throttle pre-shifted by TRAINING_THROTTLE_NEUTRAL
        before being passed in here — this class doesn't know about
        throttle's 0..1 convention).
        """
        if dt <= 0:
            return

        self.vx += input_x * self.accel_gain * dt
        self.vy += input_y * self.accel_gain * dt

        drag = max(0.0, 1.0 - self.damping * dt)
        self.vx *= drag
        self.vy *= drag

        self.x += self.vx * dt
        self.y += self.vy * dt

        # Elastic wall: clamp position, zero velocity pushing further into it.
        if self.x > self.bounds:
            self.x, self.vx = self.bounds, min(self.vx, 0.0)
        elif self.x < -self.bounds:
            self.x, self.vx = -self.bounds, max(self.vx, 0.0)

        if self.y > self.bounds:
            self.y, self.vy = self.bounds, min(self.vy, 0.0)
        elif self.y < -self.bounds:
            self.y, self.vy = -self.bounds, max(self.vy, 0.0)

    @property
    def position(self) -> tuple:
        return (self.x, self.y)
