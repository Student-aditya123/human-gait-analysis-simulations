# 🦿 Human Gait Analysis Simulation for Bipedal Robotics

> A research-grade Python simulation of the human walking cycle — from kinematics to stability analysis — with direct applications to bipedal robot locomotion.

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [What Is the Gait Cycle?](#what-is-the-gait-cycle)
3. [Stance vs Swing Phase](#stance-vs-swing-phase)
4. [Why This Matters in Robotics](#why-this-matters-in-robotics)
5. [How the Simulation Works](#how-the-simulation-works)
6. [Project Structure](#project-structure)
7. [Installation & Setup](#installation--setup)
8. [How to Run](#how-to-run)
9. [Walking Style Presets](#walking-style-presets)
10. [Key Concepts Explained](#key-concepts-explained)
11. [Robotics Mapping](#robotics-mapping)
12. [Future Improvements](#future-improvements)
13. [References](#references)

---

## Project Overview

This project simulates the human walking cycle (*gait*) using physics-based kinematic equations and visualises it with animated stick-figure graphics and multi-panel analysis plots.

It is designed to bridge the gap between **human biomechanics** and **bipedal robot locomotion planning** — demonstrating how the same principles that govern human walking are applied in robots like Boston Dynamics Atlas, Agility Robotics Digit, and Unitree H1.

**What this project produces:**
- 📈 5-panel analysis graphs (hip angles, knee flexion, COM sway, stability)
- 🎬 Real-time animated stick-figure walking simulation
- 🔢 Stability metrics and phase classification
- 🤖 Clear comments explaining each robotics concept

---

## What Is the Gait Cycle?

The **gait cycle** is one complete sequence of movements that occurs between two consecutive contacts of the same foot with the ground.

```
Heel Strike → Foot Flat → Mid Stance → Heel Off → Toe Off → Swing → Heel Strike
     │                                                              │
     └──────────────── ONE COMPLETE GAIT CYCLE ────────────────────┘
```

**Key parameters:**
| Parameter        | Typical Value       |
|-----------------|---------------------|
| Cycle frequency | ~1 Hz (1 step/sec)  |
| Walking speed   | ~1.4 m/s            |
| Step length     | ~0.75 m             |
| Hip ROM         | ±25–35°             |
| Knee max flex   | ~60–70° (swing)     |

---

## Stance vs Swing Phase

Every gait cycle is divided into two sub-phases:

```
┌─────────────────────────────────────────────────────────┐
│  GAIT CYCLE (100%)                                       │
│  ┌──────────────────────────────────┬──────────────────┐ │
│  │         STANCE PHASE (60%)       │  SWING PHASE (40%)│ │
│  │  Foot is in contact with ground  │  Foot is in air   │ │
│  └──────────────────────────────────┴──────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

### Stance Phase (60% of cycle)
- Foot is **on the ground**
- Body weight is supported
- Contains: initial contact → loading → mid-stance → terminal stance → pre-swing
- Control strategy: **impedance control** (absorb ground reaction forces)

### Swing Phase (40% of cycle)
- Foot is **in the air**
- Limb advances forward for next step
- Contains: initial swing → mid-swing → terminal swing
- Control strategy: **position control** (track foot trajectory precisely)

> **Speed note:** As walking speed increases, stance duration decreases.
> Running = <50% stance. Sprinting approaches 30% stance / 70% flight.

---

## Why This Matters in Robotics

Bipedal robots face the same physics as humans:

| Challenge               | Human Solution            | Robot Solution                    |
|------------------------|---------------------------|-----------------------------------|
| Balance during walk    | COM stays over support    | ZMP / Capture Point control       |
| Absorb ground impact   | Ankle/knee compliance     | Series Elastic Actuators (SEA)    |
| Terrain adaptation     | Reflexive muscle response | Whole-body impedance control      |
| Phase coordination     | Central Pattern Generator | CPG-based trajectory generation   |
| Fall prevention        | Stepping reflex           | Model Predictive Control (MPC)    |

Engineers study human gait because **evolution already solved the locomotion problem** over millions of years. Copying these solutions is far more efficient than designing from scratch.

---

## How the Simulation Works

### 1. Joint Angle Generation (`utils.py`)

Hip angles are modelled as sinusoidal functions:

```
θ_left(t)  = A · sin(2π·f·t)
θ_right(t) = A · sin(2π·f·t + π)   ← π phase shift = contralateral gait
```

Where:
- `A` = amplitude (~30°)
- `f` = gait frequency (~1 Hz)
- Phase offset `π` ensures legs alternate (left down = right up)

### 2. Knee Flexion

Knee angles use a **rectified shifted sine** to ensure they never go negative (the knee can't hyperextend):

```
θ_knee(t) = clip(35·sin(2πft) + 20, 0, 70)
```

### 3. Phase Classification

A time-domain mask classifies each frame:
```
stance(t) = True  if (t mod T)/T < 0.60
swing(t)  = False otherwise
```

### 4. Center of Mass Estimation

A simplified 2-segment model:
```
COM_x = (m_left · x_left + m_right · x_right) / (m_left + m_right)
COM_y = (y_left + y_right) / 2
```

Stability is flagged when `|COM_x| > 5 cm` (approximate support polygon boundary).

### 5. Animation

Stick-figure joints are computed via **planar forward kinematics**:
```
knee  = hip   + L_thigh · [sin(θ_hip), -cos(θ_hip)]
ankle = knee  + L_shin  · [sin(θ_hip - θ_knee), -cos(θ_hip - θ_knee)]
```

---

## Project Structure

```
gait-analysis/
├── simulation.py    # Core simulation, analysis, and 5-panel plot
├── animation.py     # Stick-figure walking animation (matplotlib.animation)
├── utils.py         # Math helpers: kinematics, COM, phase, noise, presets
└── README.md        # This file
```

**Module responsibilities:**
| File            | Responsibility                                      |
|----------------|------------------------------------------------------|
| `utils.py`      | Pure functions — kinematics, physics, style presets  |
| `simulation.py` | Orchestrates a full run, generates analysis plots    |
| `animation.py`  | Real-time / saved animation using FuncAnimation      |

---

## Installation & Setup

### Requirements
- Python 3.10+
- numpy
- matplotlib

### Install

```bash
# Clone or download the project
cd gait-analysis

# Install dependencies
pip install numpy matplotlib

# Optional: for saving .mp4 animations
# pip install ffmpeg-python
# (or install ffmpeg system-wide)
```

---

## How to Run

### 1. Static Analysis Plots

```bash
# Default normal gait — shows in window
python simulation.py

# Choose a walking style
python simulation.py --style slow
python simulation.py --style fast
python simulation.py --style uneven_terrain

# Simulate 6 seconds and save to file
python simulation.py --style normal --duration 6 --save output/analysis.png
```

### 2. Animation

```bash
# Live animation window
python animation.py

# Fast walking style
python animation.py --style fast --fps 30

# Save as GIF
python animation.py --style normal --save output/gait.gif

# Save as MP4 (requires ffmpeg)
python animation.py --style uneven_terrain --save output/gait.mp4
```

---

## Walking Style Presets

| Style           | Frequency | Amplitude | Speed Factor | Noise | Description                        |
|----------------|-----------|-----------|--------------|-------|------------------------------------|
| `normal`        | 1.0 Hz    | 30°       | 1.0×         | 0     | Typical adult walking (~1.4 m/s)   |
| `slow`          | 0.6 Hz    | 20°       | 0.7×         | Low   | Elderly / cautious gait            |
| `fast`          | 1.6 Hz    | 38°       | 1.6×         | Med   | Brisk walking (~2.2 m/s)           |
| `uneven_terrain`| 1.0 Hz    | 30°       | 1.0×         | High  | Normal speed on rough ground       |

---

## Key Concepts Explained

### Zero-Moment Point (ZMP)
The point on the ground where the net ground reaction force acts. If ZMP falls inside the support polygon (area of foot contact), the robot is stable. ZMP outside → imminent tip-over.

### Central Pattern Generator (CPG)
Neural circuits in the spinal cord that generate rhythmic walking patterns without conscious input. In robotics, CPGs are implemented as coupled oscillators that produce smooth, coordinated leg trajectories automatically.

### Inverted Pendulum Model
A common simplification: the body is modelled as a point mass on a rigid leg (like an inverted pendulum). This makes stability analysis tractable and is the basis for most real-time balance controllers.

### Phase Synchronization
Left and right legs must maintain a phase relationship of 180° for stable walking. Deviating from this (e.g., both legs in swing simultaneously) causes the robot to crash.

---

## Robotics Mapping

```
Human Body Part        →   Robot Equivalent
─────────────────────────────────────────────
Hip flexors / extensors → Hip pitch actuator (motor + gearbox)
Knee extensors (quads)  → Knee pitch actuator
Ankle plantar flexors   → Ankle actuator or spring (SEA)
Inner ear (vestibular)  → IMU (MPU6050 / BNO055)
Proprioception          → Joint encoders + torque sensors
Cerebellum              → Low-level balance controller (MPC / CPG)
Motor cortex            → High-level gait planner (ROS navigation stack)
```

---

## Future Improvements

- [ ] 3-D kinematics using Denavit-Hartenberg (DH) parameters  
- [ ] ZMP computation from full rigid-body dynamics  
- [ ] Reinforcement learning agent that learns to walk from scratch  
- [ ] Integration with MuJoCo / PyBullet physics engine  
- [ ] Real motion-capture data playback (GCD / C3D format)  
- [ ] Pathological gait patterns (Parkinson's, post-stroke) for clinical analysis  

---

## References

1. Winter, D.A. (2009). *Biomechanics and Motor Control of Human Movement* (4th ed.). Wiley.  
2. Vukobratović, M. & Borovac, B. (2004). Zero-Moment Point — Thirty Five Years of Its Life. *International Journal of Humanoid Robotics*.  
3. Kajita, S. et al. (2014). *Introduction to Humanoid Robotics*. Springer.  
4. Perry, J. & Burnfield, J.M. (2010). *Gait Analysis: Normal and Pathological Function* (2nd ed.). SLACK.

---

*Built as a robotics fundamentals project demonstrating the link between human biomechanics and bipedal robot locomotion planning.*
