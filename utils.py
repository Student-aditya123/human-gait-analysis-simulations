"""
utils.py — Gait Analysis Utility Functions
===========================================
Reusable math, physics, and signal helpers for the Human Gait Analysis project.

ROBOTICS CONTEXT:
  These utilities model the same quantities that a bipedal robot's firmware
  must compute in real-time: joint angles from kinematic equations, center-of-
  mass position from link masses, phase offsets between limbs, and terrain-
  noise injection for robustness testing.
"""

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# 1. TIME VECTOR GENERATION
# ──────────────────────────────────────────────────────────────────────────────

def make_time_vector(duration: float = 4.0, fps: int = 200) -> np.ndarray:
    """
    Build a uniformly-spaced time vector.

    Parameters
    ----------
    duration : float  – total simulation time in seconds
    fps      : int    – samples per second (affects animation smoothness)

    Returns
    -------
    np.ndarray of shape (duration * fps,)
    """
    return np.linspace(0, duration, int(duration * fps))


# ──────────────────────────────────────────────────────────────────────────────
# 2. GAIT CYCLE KINEMATICS
# ──────────────────────────────────────────────────────────────────────────────

def leg_angle(t: np.ndarray,
              frequency: float = 1.0,
              amplitude: float = 30.0,
              phase: float = 0.0,
              speed_factor: float = 1.0) -> np.ndarray:
    """
    Compute hip joint angle (degrees) for one leg using a sine approximation.

    The human hip swings roughly ±30° during normal walking at 1 Hz.
    A sine wave is a first-order kinematic approximation — real gait uses
    spline-interpolated joint trajectories derived from motion-capture data,
    but sine is adequate for stability analysis and robot gait planning.

    ROBOTICS MAPPING:
      In a biped robot this angle drives the hip servo (e.g., Dynamixel XL430).
      The controller converts degrees → encoder ticks at runtime.

    Parameters
    ----------
    t            : time vector
    frequency    : gait cycles per second (cadence)
    amplitude    : peak swing angle in degrees
    phase        : phase offset in radians  (π for contralateral leg)
    speed_factor : multiplier > 1 speeds up the cycle (fast walk / run)
    """
    omega = 2 * np.pi * frequency * speed_factor
    return amplitude * np.sin(omega * t + phase)


def knee_angle(t: np.ndarray,
               frequency: float = 1.0,
               speed_factor: float = 1.0) -> np.ndarray:
    """
    Approximate knee flexion angle (degrees).

    The knee only bends forward (flex 0–70°) — it never hyperextends.
    We model this with a rectified sine + DC offset so the angle stays ≥0.

    ROBOTICS MAPPING:
      Knee joints in bipeds (e.g., Atlas, Cassie) are typically constrained
      mechanically to [0°, ~130°].  The controller enforces software limits
      on top of that.
    """
    omega = 2 * np.pi * frequency * speed_factor
    raw = np.sin(omega * t) * 35  # ±35° range
    return np.clip(raw + 20, 0, 70)  # shift up; never negative


# ──────────────────────────────────────────────────────────────────────────────
# 3. STANCE / SWING PHASE CLASSIFICATION
# ──────────────────────────────────────────────────────────────────────────────

def phase_mask(t: np.ndarray,
               frequency: float = 1.0,
               stance_ratio: float = 0.6,
               phase_offset: float = 0.0) -> np.ndarray:
    """
    Return a boolean mask: True = stance phase, False = swing phase.

    Human gait is ~60% stance (foot on ground) and ~40% swing (foot in air).
    This ratio shifts with speed: runners spend more time in swing / flight.

    ROBOTICS MAPPING:
      The stance/swing flag gates which control law runs:
        • Stance  → impedance control (compliant, absorb ground reaction)
        • Swing   → position control  (track desired foot trajectory)

    Parameters
    ----------
    stance_ratio : fraction of cycle that is stance [0, 1]
    phase_offset : shift the window for the contralateral leg
    """
    period = 1.0 / frequency
    # Normalised phase in [0, 1)
    phi = ((t + phase_offset) % period) / period
    return phi < stance_ratio


# ──────────────────────────────────────────────────────────────────────────────
# 4. CENTER OF MASS ESTIMATION
# ──────────────────────────────────────────────────────────────────────────────

def compute_com(left_angle: np.ndarray,
                right_angle: np.ndarray,
                body_mass: float = 70.0,
                leg_mass_frac: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate the lateral (x) and vertical (y) COM displacement in cm.

    This is a simplified 2-segment model where each leg is treated as a
    point mass at its geometric centre.  A full rigid-body model would use
    all 14 body segments (Winter, 2009).

    ROBOTICS MAPPING:
      On a robot, COM is estimated from joint encoders + IMU fusion (EKF).
      The ZMP (Zero-Moment Point) is then computed to assess tip-over risk:
        ZMP inside support polygon → stable
        ZMP outside               → fall imminent → activate recovery reflex

    Returns
    -------
    com_x : lateral sway  (side-to-side), cm
    com_y : vertical oscillation (bobbing), cm
    """
    leg_mass = body_mass * leg_mass_frac  # ~11.2 kg per leg

    # Convert degrees → radians for trig
    left_rad  = np.deg2rad(left_angle)
    right_rad = np.deg2rad(right_angle)

    # Lateral COM: weighted average of leg lateral positions
    leg_length_cm = 90  # typical femur + tibia ~90 cm
    left_x  =  leg_length_cm * np.sin(left_rad)  * 0.5
    right_x = -leg_length_cm * np.sin(right_rad) * 0.5
    com_x = (left_x * leg_mass + right_x * leg_mass) / (2 * leg_mass)

    # Vertical COM: rises during double support, dips during single support
    # Approximated as average of vertical projections
    left_y  = leg_length_cm * np.cos(left_rad)
    right_y = leg_length_cm * np.cos(right_rad)
    com_y = (left_y + right_y) / 2

    return com_x, com_y


def stability_index(com_x: np.ndarray, threshold_cm: float = 15.0) -> np.ndarray:
    """
    Simple scalar stability score: 1 = stable, 0 = unstable.

    In our 2-segment planar model the lateral COM swings up to ±22 cm.
    Normal walking keeps COM within ±15 cm of centre — beyond that indicates
    an excessive lateral lean (fall risk).  In robotics this triggers a
    corrective side-step reflex.
    """
    return (np.abs(com_x) < threshold_cm).astype(float)


# ──────────────────────────────────────────────────────────────────────────────
# 5. TERRAIN NOISE INJECTION
# ──────────────────────────────────────────────────────────────────────────────

def add_terrain_noise(signal: np.ndarray,
                      amplitude: float = 2.0,
                      seed: int = 42) -> np.ndarray:
    """
    Inject Gaussian noise to simulate uneven terrain / sensor noise.

    In real robots, terrain irregularities perturb the foot contact point,
    requiring the controller to adapt joint torques on-the-fly.

    Parameters
    ----------
    amplitude : noise standard deviation in the same units as `signal`
    seed      : random seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, amplitude, size=signal.shape)
    return signal + noise


# ──────────────────────────────────────────────────────────────────────────────
# 6. WALKING STYLE PRESETS
# ──────────────────────────────────────────────────────────────────────────────

WALKING_STYLES = {
    "normal": {
        "frequency": 1.0,
        "amplitude": 30.0,
        "speed_factor": 1.0,
        "noise_amplitude": 0.0,
        "description": "Typical adult walking at ~1.4 m/s",
    },
    "slow": {
        "frequency": 0.6,
        "amplitude": 20.0,
        "speed_factor": 0.7,
        "noise_amplitude": 0.5,
        "description": "Slow / elderly gait with reduced range of motion",
    },
    "fast": {
        "frequency": 1.6,
        "amplitude": 38.0,
        "speed_factor": 1.6,
        "noise_amplitude": 1.0,
        "description": "Brisk walking approaching jog (~2.2 m/s)",
    },
    "uneven_terrain": {
        "frequency": 1.0,
        "amplitude": 30.0,
        "speed_factor": 1.0,
        "noise_amplitude": 5.0,
        "description": "Normal speed on rough ground with high perturbation",
    },
}


def get_style(name: str) -> dict:
    """Retrieve a named walking-style preset dict."""
    if name not in WALKING_STYLES:
        raise ValueError(f"Unknown style '{name}'. Choose from: {list(WALKING_STYLES)}")
    return WALKING_STYLES[name]
