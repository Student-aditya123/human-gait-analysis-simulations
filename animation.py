"""
animation.py — Real-Time Gait Cycle Animation
==============================================
Produces a continuously looping stick-figure animation of bipedal walking.
Overlays the lateral COM point and stance/swing labels in real time.

Run:
    python animation.py [--style normal|slow|fast|uneven_terrain] [--save output/walk.gif]

ROBOTICS CONTEXT:
  This animation is analogous to the real-time visualiser a robot engineer
  uses in RViz (ROS) or MuJoCo to inspect whether the robot's joint
  trajectories look correct before uploading to hardware.
  Key things to observe:
    • The blue COM dot should stay near the body centre — if it drifts to
      one side the robot would fall.
    • Stance and swing labels reflect which foot is load-bearing —
      incorrect phase could cause the robot to lift both feet simultaneously.
    • Hip and knee angles must remain within the robot's joint limits.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D

from utils import make_time_vector, leg_angle, knee_angle, phase_mask, compute_com, get_style, add_terrain_noise

# ── Appearance constants ────────────────────────────────────────────────────
BG          = "#0D1117"
PANEL_BG    = "#0F1923"
CLR_LEFT    = "#00C9FF"
CLR_RIGHT   = "#FF6B6B"
CLR_COM     = "#FFD166"
CLR_BODY    = "#ECEFF4"
CLR_GROUND  = "#2A3347"
ALPHA_TRAIL = 0.25

# ── Skeleton geometry (all in cm, origin = hip centre) ─────────────────────
HIP_Y        = 90    # hip height above ground
TORSO_LEN    = 50    # length of torso segment
THIGH_LEN    = 45    # femur
SHIN_LEN     = 43    # tibia
FOOT_LEN     = 18    # foot (simplified line)
HEAD_RADIUS  = 12


def forward_kinematics(hip_angle_deg: float,
                       knee_angle_deg: float,
                       side: str = "left") -> dict:
    """
    Compute 2-D joint positions from hip + knee angles.

    This is a planar 2-link forward kinematics model.

    ROBOTICS MAPPING:
      Full 3-D kinematics uses Denavit-Hartenberg (DH) parameters and
      homogeneous transformation matrices.  Here we work in the sagittal
      plane (side view) to keep the code readable.

    Parameters
    ----------
    hip_angle_deg  : hip flexion angle, degrees (+forward, -backward)
    knee_angle_deg : knee flexion angle, degrees (always ≥0)
    side           : 'left' or 'right' (mirrors x-axis)
    """
    sign = 1 if side == "left" else -1

    hip_rad  = np.deg2rad(hip_angle_deg)
    knee_rad = np.deg2rad(knee_angle_deg)

    # Hip position (fixed)
    hip = np.array([sign * 10, HIP_Y])

    # Knee = hip + thigh vector
    thigh_dir = np.array([np.sin(hip_rad), -np.cos(hip_rad)])
    knee = hip + THIGH_LEN * thigh_dir

    # Ankle = knee + shin vector (knee bends forward → subtract from thigh angle)
    shin_angle = hip_rad - knee_rad  # combined angle from vertical
    shin_dir = np.array([np.sin(shin_angle), -np.cos(shin_angle)])
    ankle = knee + SHIN_LEN * shin_dir

    # Foot (horizontal stub)
    foot_end = ankle + np.array([sign * FOOT_LEN * 0.7, -5])

    return dict(hip=hip, knee=knee, ankle=ankle, foot_end=foot_end)


def build_figure(style_name: str) -> tuple:
    """Create figure and all artist objects. Returns (fig, ax, artists)."""
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
    ax.set_facecolor(PANEL_BG)
    ax.set_xlim(-120, 120)
    ax.set_ylim(-20, 180)
    ax.set_aspect("equal")
    ax.axis("off")

    # Ground line
    ax.axhline(0, color=CLR_GROUND, lw=2, zorder=1)
    for x in range(-120, 121, 20):
        ax.plot([x, x - 8], [0, -8], color=CLR_GROUND, lw=1, alpha=0.5)

    # ── Title & labels ──────────────────────────────────────────────────────
    ax.set_title(
        f"Human Gait Simulation  |  Style: {style_name.replace('_', ' ').title()}",
        color="white", fontsize=13, fontweight="bold", pad=10,
    )

    def seg(color, lw=3, zorder=5):
        ln, = ax.plot([], [], color=color, lw=lw, solid_capstyle="round", zorder=zorder)
        return ln

    # Left leg segments
    l_thigh = seg(CLR_LEFT, 5)
    l_shin  = seg(CLR_LEFT, 4)
    l_foot  = seg(CLR_LEFT, 3)

    # Right leg segments (drawn behind)
    r_thigh = seg(CLR_RIGHT, 5, zorder=4)
    r_shin  = seg(CLR_RIGHT, 4, zorder=4)
    r_foot  = seg(CLR_RIGHT, 3, zorder=4)

    # Torso
    torso = seg(CLR_BODY, 5, zorder=6)

    # Head
    head = Circle((0, HIP_Y + TORSO_LEN + HEAD_RADIUS), HEAD_RADIUS,
                  color=CLR_BODY, zorder=6)
    ax.add_patch(head)

    # Hip joint markers
    l_hip_dot = ax.scatter([], [], color=CLR_LEFT,  s=70, zorder=7)
    r_hip_dot = ax.scatter([], [], color=CLR_RIGHT, s=70, zorder=7)

    # COM point
    com_dot = Circle((0, HIP_Y), 7, color=CLR_COM, zorder=8)
    ax.add_patch(com_dot)
    com_trail_x, com_trail_y = [], []
    com_trail, = ax.plot([], [], color=CLR_COM, lw=1.2, alpha=ALPHA_TRAIL, zorder=7)

    # Phase text labels
    l_phase_txt = ax.text(-80, 10, "LEFT: STANCE", color=CLR_LEFT,  fontsize=9,
                          fontweight="bold", ha="center", va="bottom")
    r_phase_txt = ax.text( 80, 10, "RIGHT: STANCE", color=CLR_RIGHT, fontsize=9,
                           fontweight="bold", ha="center", va="bottom")

    # Time / cycle counter
    time_txt = ax.text(-115, 170, "t = 0.00 s", color="#8892A4",
                       fontsize=9, va="top")
    cycle_txt = ax.text(-115, 158, "Cycle: 0", color="#8892A4",
                        fontsize=9, va="top")

    # COM sway bar (horizontal indicator)
    ax.text(0, -14, "← Lateral COM Sway →", color="#556070",
            fontsize=8, ha="center", va="top")
    sway_bar, = ax.plot([], [], color=CLR_COM, lw=4, alpha=0.7, zorder=6)
    ax.plot([-40, 40], [-10, -10], color="#1E2640", lw=8, zorder=5)

    # Legend
    legend_elems = [
        Line2D([0], [0], color=CLR_LEFT,  lw=3, label="Left Leg"),
        Line2D([0], [0], color=CLR_RIGHT, lw=3, label="Right Leg"),
        Line2D([0], [0], color=CLR_COM,   lw=2, label="COM (lateral)"),
    ]
    ax.legend(handles=legend_elems, loc="upper right",
              facecolor="#0D1117", edgecolor="#2A3347",
              labelcolor="white", fontsize=9, framealpha=0.9)

    artists = dict(
        l_thigh=l_thigh, l_shin=l_shin, l_foot=l_foot,
        r_thigh=r_thigh, r_shin=r_shin, r_foot=r_foot,
        torso=torso, head=head,
        l_hip_dot=l_hip_dot, r_hip_dot=r_hip_dot,
        com_dot=com_dot, com_trail=com_trail,
        com_trail_x=com_trail_x, com_trail_y=com_trail_y,
        l_phase_txt=l_phase_txt, r_phase_txt=r_phase_txt,
        time_txt=time_txt, cycle_txt=cycle_txt,
        sway_bar=sway_bar,
    )
    return fig, ax, artists


def animate(style_name: str = "normal",
            duration: float = 4.0,
            fps: int = 60,
            save_path: str | None = None) -> None:
    """
    Build and display (or save) the gait animation.

    Parameters
    ----------
    fps       : animation frames per second (lower = faster render)
    save_path : if set, save to this .gif/.mp4 instead of displaying
    """
    style = get_style(style_name)
    freq  = style["frequency"]
    amp   = style["amplitude"]
    spd   = style["speed_factor"]
    noise = style["noise_amplitude"]

    t = make_time_vector(duration, fps)
    N = len(t)

    # Pre-compute all trajectories (fast)
    left_hip  = leg_angle(t, freq, amp, phase=0.0,  speed_factor=spd)
    right_hip = leg_angle(t, freq, amp, phase=np.pi, speed_factor=spd)
    left_knee  = knee_angle(t, freq, spd)
    right_knee = knee_angle(t, freq, spd)

    if noise > 0:
        left_hip  = add_terrain_noise(left_hip,  noise, seed=1)
        right_hip = add_terrain_noise(right_hip, noise, seed=2)

    left_stance  = phase_mask(t, freq, 0.60, 0.0)
    right_stance = phase_mask(t, freq, 0.60, 0.5 / freq)
    com_x, com_y = compute_com(left_hip, right_hip)

    fig, ax, art = build_figure(style_name)

    def update(frame: int):
        i = frame % N  # loop forever
        cycle_num = frame // N

        lh  = forward_kinematics(left_hip[i],  left_knee[i],  "left")
        rh  = forward_kinematics(right_hip[i], right_knee[i], "right")

        # Helper: update a line segment from two (x,y) points
        def update_seg(line, p1, p2):
            line.set_data([p1[0], p2[0]], [p1[1], p2[1]])

        # Right leg (drawn first = behind)
        update_seg(art["r_thigh"], rh["hip"],  rh["knee"])
        update_seg(art["r_shin"],  rh["knee"], rh["ankle"])
        update_seg(art["r_foot"],  rh["ankle"],rh["foot_end"])

        # Left leg (in front)
        update_seg(art["l_thigh"], lh["hip"],  lh["knee"])
        update_seg(art["l_shin"],  lh["knee"], lh["ankle"])
        update_seg(art["l_foot"],  lh["ankle"],lh["foot_end"])

        # Torso and head (centred between hips, always upright)
        torso_base = np.array([0, HIP_Y])
        torso_top  = np.array([0, HIP_Y + TORSO_LEN])
        update_seg(art["torso"], torso_base, torso_top)
        art["head"].center = (0, HIP_Y + TORSO_LEN + HEAD_RADIUS)

        # Hip dots
        art["l_hip_dot"].set_offsets([lh["hip"]])
        art["r_hip_dot"].set_offsets([rh["hip"]])

        # COM
        cx = np.clip(com_x[i], -40, 40)  # keep inside display
        art["com_dot"].center = (cx * 0.6, HIP_Y)

        # COM trail (last 30 frames)
        trail_x = art["com_trail_x"]
        trail_y = art["com_trail_y"]
        trail_x.append(cx * 0.6)
        trail_y.append(HIP_Y)
        if len(trail_x) > 30:
            trail_x.pop(0)
            trail_y.pop(0)
        art["com_trail"].set_data(trail_x, trail_y)

        # COM sway bar
        art["sway_bar"].set_data([0, cx], [-10, -10])

        # Phase labels
        art["l_phase_txt"].set_text(
            f"LEFT:  {'STANCE ⬇' if left_stance[i] else 'SWING  ↑'}")
        art["r_phase_txt"].set_text(
            f"RIGHT: {'STANCE ⬇' if right_stance[i] else 'SWING  ↑'}")

        # Time / cycle
        art["time_txt"].set_text(f"t = {t[i]:.2f} s")
        art["cycle_txt"].set_text(f"Cycle: {cycle_num + 1}")

        return (art["l_thigh"], art["l_shin"], art["l_foot"],
                art["r_thigh"], art["r_shin"], art["r_foot"],
                art["torso"], art["head"],
                art["l_hip_dot"], art["r_hip_dot"],
                art["com_dot"], art["com_trail"],
                art["l_phase_txt"], art["r_phase_txt"],
                art["time_txt"], art["cycle_txt"],
                art["sway_bar"])

    interval_ms = int(1000 / fps)
    anim = animation.FuncAnimation(
        fig, update,
        frames=N * 3,         # play 3 full loops
        interval=interval_ms,
        blit=True,
    )

    if save_path:
        print(f"[animation] Saving to {save_path} (this may take a moment)…")
        writer = (animation.FFMpegWriter(fps=fps) if save_path.endswith(".mp4")
                  else animation.PillowWriter(fps=fps))
        anim.save(save_path, writer=writer, dpi=100)
        print(f"[animation] Saved → {save_path}")
        plt.close()
    else:
        plt.tight_layout()
        plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Gait Animation")
    parser.add_argument("--style",  default="normal",
                        choices=["normal", "slow", "fast", "uneven_terrain"])
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--fps",    type=int, default=30)
    parser.add_argument("--save",   type=str, default=None,
                        help="Save path, e.g. output/walk.gif or walk.mp4")
    args = parser.parse_args()

    print(f"[animation] Style: {args.style} | Duration: {args.duration}s | FPS: {args.fps}")
    animate(args.style, args.duration, args.fps, args.save)


if __name__ == "__main__":
    main()
