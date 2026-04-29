"""
simulation.py — Human Gait Cycle Simulation & Stability Analysis
================================================================
Generates and plots:
  1. Hip joint angles for left and right legs across a full gait cycle.
  2. Knee flexion angles.
  3. Stance / swing phase indicators.
  4. Lateral and vertical COM trajectories.
  5. Stability index over time.

Run:
    python simulation.py [--style normal|slow|fast|uneven_terrain] [--duration 4]

ROBOTICS CONTEXT — WHY THIS MATTERS:
  Bipedal robots (Boston Dynamics Atlas, Agility Robotics Digit, UBTECH Walker)
  must replicate human-like gait to traverse human environments efficiently.
  Understanding these kinematic patterns lets engineers:
    • Design joint angle reference trajectories for servo controllers.
    • Tune PD / torque controllers to track those references.
    • Implement ZMP-based balance controllers (inverted-pendulum model).
    • Test fall-detection algorithms against COM excursion thresholds.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from utils import (
    make_time_vector,
    leg_angle,
    knee_angle,
    phase_mask,
    compute_com,
    stability_index,
    add_terrain_noise,
    get_style,
)

# ── Colour palette ─────────────────────────────────────────────────────────────
CLR_LEFT    = "#00C9FF"   # cyan-blue
CLR_RIGHT   = "#FF6B6B"  # coral-red
CLR_COM_X   = "#FFD166"  # amber
CLR_COM_Y   = "#06D6A0"  # emerald
CLR_STABLE  = "#A8DADC"
CLR_UNSTABLE = "#E63946"
BG          = "#0D1117"
PANEL_BG    = "#161B22"


# ──────────────────────────────────────────────────────────────────────────────
# CORE SIMULATION FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def run_simulation(style_name: str = "normal",
                   duration: float = 4.0,
                   fps: int = 200,
                   noisy: bool = False) -> dict:
    """
    Execute one full gait simulation run.

    Parameters
    ----------
    style_name : walking preset name (see utils.WALKING_STYLES)
    duration   : seconds to simulate
    fps        : time-vector resolution
    noisy      : force noise injection regardless of style setting

    Returns
    -------
    dict with keys: t, left_hip, right_hip, left_knee, right_knee,
                    left_stance, right_stance, com_x, com_y, stability
    """
    style = get_style(style_name)
    freq  = style["frequency"]
    amp   = style["amplitude"]
    spd   = style["speed_factor"]
    noise = style["noise_amplitude"] if (noisy or style["noise_amplitude"] > 0) else 0.0

    t = make_time_vector(duration, fps)

    # ── Joint angles ──────────────────────────────────────────────────────────
    # Left and right legs are π radians (180°) out of phase — contralateral gait
    # ROBOTICS: phase offset = π enforces alternating leg swing, preventing
    #           both legs from lifting simultaneously (double-swing = fall).
    left_hip  = leg_angle(t, freq, amp, phase=0.0,  speed_factor=spd)
    right_hip = leg_angle(t, freq, amp, phase=np.pi, speed_factor=spd)

    left_knee  = knee_angle(t, freq, spd)
    right_knee = knee_angle(t, freq, spd)  # symmetric for normal gait

    # Apply terrain noise to simulate real-world perturbations
    if noise > 0:
        left_hip   = add_terrain_noise(left_hip,  noise, seed=1)
        right_hip  = add_terrain_noise(right_hip, noise, seed=2)
        left_knee  = add_terrain_noise(left_knee, noise * 0.5, seed=3)
        right_knee = add_terrain_noise(right_knee, noise * 0.5, seed=4)

    # ── Phase masks ───────────────────────────────────────────────────────────
    left_stance  = phase_mask(t, freq, 0.60, phase_offset=0.0)
    right_stance = phase_mask(t, freq, 0.60, phase_offset=0.5 / freq)

    # ── Center of Mass ────────────────────────────────────────────────────────
    com_x, com_y = compute_com(left_hip, right_hip)

    # ── Stability ─────────────────────────────────────────────────────────────
    stab = stability_index(com_x, threshold_cm=5.0)

    return dict(
        t=t,
        left_hip=left_hip,   right_hip=right_hip,
        left_knee=left_knee, right_knee=right_knee,
        left_stance=left_stance, right_stance=right_stance,
        com_x=com_x, com_y=com_y,
        stability=stab,
        style=style,
        style_name=style_name,
    )


# ──────────────────────────────────────────────────────────────────────────────
# PLOTTING
# ──────────────────────────────────────────────────────────────────────────────

def plot_simulation(data: dict, save_path: str | None = None) -> None:
    """
    Render a 5-panel analysis figure.

    Panels
    ------
    1. Hip joint angles (left vs right) + stance shading
    2. Knee flexion angles
    3. Lateral COM sway (balance indicator)
    4. Vertical COM oscillation
    5. Stability index (1 = stable, 0 = unstable)
    """
    t   = data["t"]
    fig = plt.figure(figsize=(16, 13), facecolor=BG)
    fig.suptitle(
        f"Human Gait Analysis — '{data['style_name'].replace('_', ' ').title()}' Style\n"
        f"{data['style']['description']}",
        color="white", fontsize=15, fontweight="bold", y=0.98,
    )

    gs = gridspec.GridSpec(5, 1, figure=fig, hspace=0.55,
                           top=0.93, bottom=0.05, left=0.08, right=0.97)

    def styled_ax(idx, title, ylabel):
        ax = fig.add_subplot(gs[idx])
        ax.set_facecolor(PANEL_BG)
        ax.set_title(title, color="#C0C9D8", fontsize=10, loc="left", pad=4)
        ax.set_ylabel(ylabel, color="#8892A4", fontsize=9)
        ax.tick_params(colors="#8892A4", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#2A3347")
        ax.grid(color="#1E2640", linewidth=0.5, alpha=0.8)
        return ax

    # ── Panel 1: Hip angles ───────────────────────────────────────────────────
    ax1 = styled_ax(0, "① Hip Joint Angles  [Stance = shaded region]", "Degrees (°)")
    ax1.plot(t, data["left_hip"],  color=CLR_LEFT,  lw=1.8, label="Left Hip")
    ax1.plot(t, data["right_hip"], color=CLR_RIGHT, lw=1.8, label="Right Hip", alpha=0.85)
    # Shade stance phases
    ax1.fill_between(t, -45, 45, where=data["left_stance"],
                     alpha=0.12, color=CLR_LEFT,  label="Left Stance (60%)")
    ax1.fill_between(t, -45, 45, where=data["right_stance"],
                     alpha=0.08, color=CLR_RIGHT, label="Right Stance (60%)")
    ax1.axhline(0, color="#334155", lw=0.8, linestyle="--")
    ax1.set_ylim(-45, 45)
    ax1.legend(loc="upper right", fontsize=8,
               facecolor="#0D1117", edgecolor="#2A3347", labelcolor="white",
               ncol=2, framealpha=0.85)

    # ── Panel 2: Knee angles ──────────────────────────────────────────────────
    ax2 = styled_ax(1, "② Knee Flexion Angles  [Swing: peak flex; Stance: near extension]", "Degrees (°)")
    ax2.plot(t, data["left_knee"],  color=CLR_LEFT,  lw=1.6, label="Left Knee")
    ax2.plot(t, data["right_knee"], color=CLR_RIGHT, lw=1.6, label="Right Knee", alpha=0.85)
    ax2.set_ylim(-5, 80)
    ax2.legend(loc="upper right", fontsize=8,
               facecolor="#0D1117", edgecolor="#2A3347", labelcolor="white", framealpha=0.85)

    # ── Panel 3: Lateral COM ──────────────────────────────────────────────────
    ax3 = styled_ax(2, "③ Lateral COM Sway  [Side-to-side balance — should stay within ±15 cm]", "cm")
    ax3.plot(t, data["com_x"], color=CLR_COM_X, lw=1.8, label="COM (lateral)")
    ax3.axhspan(-15, 15, color="#1E3A2F", alpha=0.4, label="Stable zone (±15 cm)")
    ax3.axhline( 15, color="#E63946", lw=0.8, linestyle="--", alpha=0.7)
    ax3.axhline(-15, color="#E63946", lw=0.8, linestyle="--", alpha=0.7)
    ax3.legend(loc="upper right", fontsize=8,
               facecolor="#0D1117", edgecolor="#2A3347", labelcolor="white", framealpha=0.85)

    # ── Panel 4: Vertical COM ─────────────────────────────────────────────────
    ax4 = styled_ax(3, "④ Vertical COM Oscillation  [Body rises during double-support, dips during swing]", "cm")
    ax4.plot(t, data["com_y"], color=CLR_COM_Y, lw=1.8, label="COM (vertical)")
    ax4.legend(loc="upper right", fontsize=8,
               facecolor="#0D1117", edgecolor="#2A3347", labelcolor="white", framealpha=0.85)

    # ── Panel 5: Stability index ──────────────────────────────────────────────
    ax5 = styled_ax(4, "⑤ Stability Index  [1 = Balanced | 0 = Unstable / Tip-over risk]", "Stable?")
    ax5.fill_between(t, 0, data["stability"],
                     where=data["stability"] == 1,
                     color=CLR_STABLE,  alpha=0.7, label="Stable")
    ax5.fill_between(t, 0, 1,
                     where=data["stability"] == 0,
                     color=CLR_UNSTABLE, alpha=0.5, label="Unstable")
    ax5.set_ylim(-0.05, 1.2)
    ax5.set_yticks([0, 1])
    ax5.set_yticklabels(["Unstable", "Stable"], color="#8892A4", fontsize=8)
    ax5.legend(loc="upper right", fontsize=8,
               facecolor="#0D1117", edgecolor="#2A3347", labelcolor="white", framealpha=0.85)
    ax5.set_xlabel("Time (seconds)", color="#8892A4", fontsize=9)

    # ── Stability summary text ─────────────────────────────────────────────────
    stable_pct = data["stability"].mean() * 100
    ax5.text(0.01, 1.08,
             f"Stable fraction: {stable_pct:.1f}%",
             transform=ax5.transAxes,
             color=CLR_STABLE if stable_pct > 80 else CLR_UNSTABLE,
             fontsize=9, fontweight="bold")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
        print(f"[simulation] Saved figure → {save_path}")
    else:
        plt.show()
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Human Gait Simulation")
    parser.add_argument("--style",    default="normal",
                        choices=["normal", "slow", "fast", "uneven_terrain"])
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--save",     type=str,   default=None,
                        help="Path to save figure (e.g. output/sim.png)")
    args = parser.parse_args()

    print(f"[simulation] Running '{args.style}' gait for {args.duration}s …")
    data = run_simulation(style_name=args.style, duration=args.duration)

    # Print a quick console summary
    stable_pct = data["stability"].mean() * 100
    print(f"[simulation] Style      : {data['style']['description']}")
    print(f"[simulation] Stable %   : {stable_pct:.1f}%")
    print(f"[simulation] Max COM sway: {np.abs(data['com_x']).max():.2f} cm")

    plot_simulation(data, save_path=args.save)


if __name__ == "__main__":
    main()
