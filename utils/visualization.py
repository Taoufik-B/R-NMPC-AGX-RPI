"""Visualization helpers for NMPC results.

This module provides concise plotting utilities used across the project.
Commented-out development code was removed and inline comments were
made clearer. No runtime logic was changed.
"""

import numpy as np
from numpy import sin, cos, pi
import matplotlib.pyplot as plt
from matplotlib import animation
import logging
from utils.logger import get_logger

log_level = logging.NOTSET
logger = get_logger(__name__)


def _create_triangle(state, h=2, w=1.5):
    """Return triangle vertex coordinates for a vehicle marker.

    state: (x, y, theta)
    h: nose length
    w: width of the base
    """
    x, y, th = state
    triangle = np.array([[h, 0], [0, w / 2], [0, -w / 2], [h, 0]]).T
    rotation = np.array([[cos(th), -sin(th)], [sin(th), cos(th)]])
    coords = np.array([[x, y]]) + (rotation @ triangle).T
    return coords[:3, :]


def plot_annimate(trajectory, params, cat_states, cat_controls, t, step_horizon, N, reference, scenario, save=False):
    """Animate NMPC rollout and controls.

    This function keeps the original public API (note the historic
    misspelling `annimate`) so callers remain compatible.
    """

    def init():
        return (
            path_p,
            horizon_p,
            params_p,
            current_state,
            velocity_p,
            vref_p,
            delta_p,
            yaw_v_p,
            yaw_ref_p,
            phi_p,
        )

    def animate(i):
        # extract current state and control
        x = cat_states[0, 0, i]
        y = cat_states[1, 0, i]
        psi = cat_states[2, 0, i]
        v = cat_states[3, 0, i]
        delta = cat_states[4, 0, i]

        # horizon parameters
        vref_new = params[3, 1, i]
        yawp = params[2, 1, i]

        # steering rate phi (use previous sample if at last frame)
        phi = cat_controls[1, 0, i - 1] if i == len(t) else cat_controls[1, 0, i]

        if i == 0:
            path_p.set_data([], [])
            params_p.set_data([], [])
            velocity_p.set_data([], [])
            vref_p.set_data([], [])
            delta_p.set_data([], [])
            yaw_ref_p.set_data([], [])
            yaw_v_p.set_data([], [])
            phi_p.set_data([], [])

        path_p.set_data(np.hstack((path_p.get_xdata(), x)), np.hstack((path_p.get_ydata(), y)))
        horizon_p.set_data(cat_states[0, :, i], cat_states[1, :, i])
        params_p.set_data(params[0, 1:, i], params[1, 1:, i])

        velocity_p.set_data(np.hstack((velocity_p.get_xdata(), i)), np.hstack((velocity_p.get_ydata(), v)))
        vref_p.set_data(np.hstack((vref_p.get_xdata(), i)), np.hstack((vref_p.get_ydata(), vref_new)))
        delta_p.set_data(np.hstack((delta_p.get_xdata(), i)), np.hstack((delta_p.get_ydata(), delta)))
        yaw_ref_p.set_data(np.hstack((yaw_ref_p.get_xdata(), i)), np.hstack((yaw_ref_p.get_ydata(), yawp)))
        yaw_v_p.set_data(np.hstack((yaw_v_p.get_xdata(), i)), np.hstack((yaw_v_p.get_ydata(), psi)))
        phi_p.set_data(np.hstack((phi_p.get_xdata(), i)), np.hstack((phi_p.get_ydata(), phi)))

        current_state.set_xy(_create_triangle([x, y, psi]))

        return init()

    # create figure and axes
    fig = plt.figure(figsize=(15, 15), layout="constrained")
    axs = fig.subplot_mosaic([["speed", "path"], ["yaw", "path"], ["delta", "rmse"]])

    axs["path"].set_title("Path")
    axs["path"].set_xlabel("x position (m)")
    axs["path"].set_ylabel("y position (m)")

    axs["yaw"].set_title("Heading angle")
    axs["yaw"].set_xlabel("time (s)")
    axs["yaw"].set_ylabel("psi angle (rad)")

    axs["delta"].set_title("Steering angle")
    axs["delta"].set_xlabel("time (s)")
    axs["delta"].set_ylabel("delta angle (rad)")

    axs["speed"].set_title("Velocity")
    axs["speed"].set_xlabel("time (s)")
    axs["speed"].set_ylabel("velocity (m/s)")

    axs["rmse"].set_title("Root Mean Square Error")
    axs["rmse"].set_xlabel("time (s)")
    axs["rmse"].set_ylabel("RMSE")

    for ax in axs.values():
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    path_p, = axs["path"].plot([], [], "k", alpha=0.6, linewidth=2, label="Reference path")
    horizon_p, = axs["path"].plot([], [], "x-g", alpha=0.4, label="MPC horizon")
    params_p, = axs["path"].plot([], [], "o-", color="orange", alpha=0.6, label="Parametrized trajectory")

    velocity_p, = axs["speed"].step([], [], "--b", alpha=0.8, label="Vehicle Velocity")
    vref_p, = axs["speed"].step([], [], "--k", alpha=0.4, label="Reference Velocity")
    axs["speed"].legend(loc="upper right")

    delta_p, = axs["delta"].plot([], [], "b", alpha=0.8, label="Vehicle Steering Angle (rad)")
    phi_p, = axs["delta"].step([], [], "--c", alpha=0.4, label="Vehicle Steering rate (rad/s)")
    axs["delta"].legend(loc="upper right")

    yaw_v_p, = axs["yaw"].plot([], [], color="orange", alpha=0.8, label="Vehicle Heading Angle")
    yaw_ref_p, = axs["yaw"].plot([], [], "--k", alpha=0.4, label="Reference Heading Angle")
    axs["yaw"].legend(loc="upper right")

    velocity_p.axes.set_xlim(xmin=0, xmax=len(t))
    velocity_p.axes.set_ylim(ymin=0, ymax=25)
    axs["delta"].axes.set_xlim(xmin=0, xmax=len(t))
    axs["delta"].axes.set_ylim(ymin=-1, ymax=1)
    yaw_ref_p.axes.set_xlim(xmin=0, xmax=len(t))
    yaw_ref_p.axes.set_ylim(ymin=-7, ymax=7)
    yaw_v_p.axes.set_xlim(xmin=0, xmax=len(t))
    yaw_v_p.axes.set_ylim(ymin=-7, ymax=7)

    trajectory_plot, = axs["path"].plot(trajectory[:, 0], trajectory[:, 1], "ob", alpha=0.3)

    current_triangle = _create_triangle(reference[:3])
    current_state = axs["path"].fill(current_triangle[:, 0], current_triangle[:, 1], color="m", label="Vehicle position")[0]

    target_triangle = _create_triangle(reference[2:-1])
    axs["path"].legend(loc="center right")

    sim = animation.FuncAnimation(
        fig=fig,
        func=animate,
        init_func=init,
        frames=len(t),
        interval=int(100 * step_horizon),
        blit=True,
        repeat=True,
    )

    fig.suptitle(f"{scenario}\n N={N}, dT={step_horizon}", fontsize=24)
    plt.show()

    if save:
        sim.save(f"./figures/fig_{scenario}.gif", writer="ffmpeg", fps=30)
        plt.savefig(f"./figures/fig_{scenario}.png")

    return


def plot_simulate(trajectory, p_x, p_u, cat_states, cat_controls, t, step_horizon, N, reference, performance, scenario, save=False):

    fig = plt.figure(figsize=(20, 20), layout="constrained")
    axs = fig.subplot_mosaic(
        [
            ["speed", "path"],
            ["speed", "path"],
            ["yaw", "path"],
            ["yaw", "path"],
            ["delta", "rmse_x"],
            ["delta", "rmse_y"],
            ["perf", "rmse_psi"],
        ]
    )

    axs["path"].set_title("Path")
    axs["path"].set_xlabel("x position (m)")
    axs["path"].set_ylabel("y position (m)")

    axs["yaw"].set_title("Heading angle")
    axs["yaw"].set_xlabel("time (s)")
    axs["yaw"].set_ylabel("psi angle (rad)")

    axs["delta"].set_title("Steering angle")
    axs["delta"].set_xlabel("time (s)")
    axs["delta"].set_ylabel("delta angle (rad)")

    axs["speed"].set_title("Velocity")
    axs["speed"].set_xlabel("time (s)")
    axs["speed"].set_ylabel("velocity (m/s)")

    axs["rmse_x"].set_title("Root Mean Square Error")
    axs["rmse_x"].set_xlabel("time (s)")
    axs["rmse_y"].set_xlabel("time (s)")
    axs["rmse_psi"].set_xlabel("time (s)")

    axs["perf"].set_title("NMPC Performance")
    axs["perf"].set_xlabel("time (s)")

    for ax in axs.values():
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    path_p, = axs["path"].plot(cat_states[0, 0, :], cat_states[1, 0, :], "k", alpha=0.4, linewidth=1, label="Vehicle path")

    velocity_p, = axs["speed"].step(t, cat_states[3, 0, :], "--b", alpha=0.8, label="Vehicle Velocity")
    vref_p, = axs["speed"].plot(t, p_x[3, 0, :], "--k", alpha=0.4, label="Reference Velocity")
    axs["speed"].legend(loc="upper right")

    delta_p, = axs["delta"].plot(t, cat_states[4, 0, :], "b", alpha=0.8, label="Vehicle Steering Angle (rad)")
    axs["delta"].legend(loc="upper right")

    yaw_v_p, = axs["yaw"].plot(t, cat_states[2, 0, :], color="orange", alpha=0.8, label="Vehicle Heading Angle")
    yaw_ref_p, = axs["yaw"].plot(t, p_x[2, 0, :], "--k", alpha=0.4, label="Reference Heading Angle")
    axs["yaw"].legend(loc="upper right")

    # RMSE computed over the horizon
    rmse_X = np.linalg.norm(cat_states[:3, 1 : N + 1, :] - p_x[:3, :-1, :], axis=1) / N
    rmse_x, = axs["rmse_x"].plot(t, rmse_X[0, :], "b", alpha=0.8, label="RMSE x")
    rmse_y, = axs["rmse_y"].plot(t, rmse_X[1, :], "g", alpha=0.8, label="RMSE y")
    rmse_psi, = axs["rmse_psi"].plot(t, rmse_X[2, :], color="orange", alpha=0.8, label="RMSE psi")
    axs["rmse_x"].axline((0, 0.5), (1, 0.5), color="red", linestyle="dashed")
    axs["rmse_y"].axline((0, 0.5), (1, 0.5), color="red", linestyle="dashed")
    axs["rmse_psi"].axline((0, 0.5), (1, 0.5), color="red", linestyle="dashed")
    axs["rmse_x"].legend(loc="upper right")
    axs["rmse_y"].legend(loc="upper right")
    axs["rmse_psi"].legend(loc="upper right")

    yaw_ref_p.axes.set_ylim(ymin=-7, ymax=7)
    yaw_v_p.axes.set_ylim(ymin=-7, ymax=7)

    trajectory_plot, = axs["path"].plot(trajectory[:, 0], trajectory[:, 1], "ob", alpha=0.3, label="Reference path")
    spline_plot, = axs["path"].plot(p_x[0, 0, :], p_x[1, 0, :], "--r", alpha=0.3, label="Spline path")

    start = axs["path"].scatter(trajectory[0, 0], trajectory[0, 1], c="b", marker="o", s=100, label="Start")
    finish = axs["path"].scatter(trajectory[-1, 0], trajectory[-1, 1], c="r", marker="s", s=100, label="Finish")

    perf_iter = axs["perf"].plot(t, performance[0, 0, :], "b", alpha=0.5, label="Performance iterations")
    axs["perf"].legend(loc="upper right")
    axs["path"].legend(loc="lower right")

    fig.suptitle(f"{scenario}\n N={N}, dT={step_horizon}", fontsize=24)

    if save:
        plt.savefig(f"./data/figures/fig_{scenario}.png", dpi=600)
    else:
        plt.show()

    return


def plot_compare(trajectory, params, cat_states, cat_controls, t, step_horizon, N, reference, performance, scenario, save=False):

    fig = plt.figure(figsize=(20, 20), layout="constrained")
    axs = fig.subplot_mosaic([
        ["speed", "path"],
        ["speed", "path"],
        ["yaw", "path"],
        ["yaw", "path"],
        ["delta", "rmse_x"],
        ["delta", "rmse_y"],
        ["perf", "rmse_psi"],
    ])

    axs["path"].set_title("Path")
    axs["path"].set_xlabel("x position (m)")
    axs["path"].set_ylabel("y position (m)")

    axs["yaw"].set_title("Heading angle")
    axs["yaw"].set_xlabel("time (s)")
    axs["yaw"].set_ylabel("psi angle (rad)")

    axs["delta"].set_title("Steering angle")
    axs["delta"].set_xlabel("time (s)")
    axs["delta"].set_ylabel("delta angle (rad)")

    axs["speed"].set_title("Velocity")
    axs["speed"].set_xlabel("time (s)")
    axs["speed"].set_ylabel("velocity (m/s)")

    for ax in axs.values():
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

    path_p, = axs["path"].plot(cat_states[0, 0, :], cat_states[1, 0, :], "k", alpha=0.4, linewidth=1, label="Vehicle path")
    spline_plot, = axs["path"].plot(params[0, 0, :], params[1, 0, :], "--r", alpha=0.3, label="Spline path")

    velocity_p, = axs["speed"].step(t, cat_states[3, 0, :], "--b", alpha=0.8, label="Vehicle Velocity")
    vref_p, = axs["speed"].plot(t, params[3, 0, :], "--k", alpha=0.4, label="Reference Velocity")
    axs["speed"].legend(loc="upper right")

    delta_p, = axs["delta"].plot(t, cat_states[4, 0, :], "b", alpha=0.8, label="Vehicle Steering Angle (rad)")
    axs["delta"].legend(loc="upper right")

    yaw_v_p, = axs["yaw"].plot(t, cat_states[2, 0, :], color="orange", alpha=0.8, label="Vehicle Heading Angle")
    yaw_ref_p, = axs["yaw"].plot(t, params[2, 0, :], "--k", alpha=0.4, label="Reference Heading Angle")
    axs["yaw"].legend(loc="upper right")

    rmse_X = np.linalg.norm(cat_states[:3, 1 : N + 1, :] - params[:3, :, :], axis=1) / N
    rmse_x, = axs["rmse_x"].plot(t, rmse_X[0, :], "b", alpha=0.8, label="RMSE x")
    rmse_y, = axs["rmse_y"].plot(t, rmse_X[1, :], "g", alpha=0.8, label="RMSE y")
    rmse_psi, = axs["rmse_psi"].plot(t, rmse_X[2, :], color="orange", alpha=0.8, label="RMSE psi")
    axs["rmse_x"].legend(loc="upper right")
    axs["rmse_y"].legend(loc="upper right")
    axs["rmse_psi"].legend(loc="upper right")

    trajectory_plot, = axs["path"].plot(trajectory[:, 0], trajectory[:, 1], "ob", alpha=0.3, label="Reference path")

    start = axs["path"].scatter(trajectory[0, 0], trajectory[0, 1], c="b", marker="o", s=100, label="Start")
    finish = axs["path"].scatter(trajectory[-1, 0], trajectory[-1, 1], c="r", marker="s", s=100, label="Finish")

    perf_iter = axs["perf"].plot(t, performance[0, 0, :], "b", alpha=0.5, label="Performance iterations")
    axs["perf"].legend(loc="upper right")
    axs["path"].legend(loc="upper right")

    fig.suptitle(f"{scenario}\n N={N}, dT={step_horizon}", fontsize=24)

    if save:
        plt.savefig(f"./data/figures/fig_{scenario}.png", dpi=600)
    else:
        plt.show()

    return


if __name__ == '__main__':
    from trajectory import ReferenceTrajectory
    scenario = 'sc_carla_town_03_straight_0#010_10'
    path = 'data/histories'

    x = np.load(f'{path}/x_{scenario}.npy')
    u = np.load(f'{path}/u_{scenario}.npy')
    p_x = np.load(f'{path}/p_x_{scenario}.npy')
    p_u = np.load(f'{path}/p_u_{scenario}.npy')

    logger.info(f"Shapes - x: {x.shape}, u: {u.shape}, p_x: {p_x.shape}, p_u: {p_u.shape}")

    trajectory = ReferenceTrajectory(f'maps/carla_town03_straight_0.npy', 100, 5, 0, -1)

    plot_annimate(
        trajectory=trajectory.path,
        params=p_x,
        cat_states=x,
        cat_controls=u,
        t=np.arange(0, len(x[0, 0, :])),
        step_horizon=0.1,
        N=10,
        reference=trajectory.get_reference(),
        scenario=scenario,
        save=False,
    )