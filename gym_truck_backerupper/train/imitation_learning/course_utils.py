import numpy as np

COURSES = [
    ("1 Straight line", [28.0, 0.0, 180.0], [-28.0, 0.0, 180.0]),
    ("2 Circular", [28.0, -20.0, 180.0], [2.0, 22.0, 90.0]),
    ("3 S-shaped", [28.0, -8.0, 180.0], [-29.0, 8.0, 180.0]),
    ("4 Roundabout", [6.72, -10.0, 90.0], [20.43, -13.72, 0.0]),
]

DEFAULT_SPEED = 0.35

def apply_easy_params(sim, forward: bool):
    sim.manual_params(L2=7.0, h=0.0)
    sim.H_c = sim.L2 / 3.0
    sim.H_t = sim.L2 / 3.0
    sim.max_hitch = np.radians(110.0)
    sim.max_path_error = 16.0
    sim.max_heading_error = np.radians(85.0)
    sim.goal_dist_tol = 1.5
    sim.goal_heading_tol = np.radians(20.0)
    sim.dock_touch_tol = 0.12
    sim.dock_active_half_width = 6.0
    # More time for slow manual demos (~60 m paths at 0.35 m/s need >160 s)
    sim.t_final = 500.0
    sim.num_steps = int((sim.t_final - sim.t0) / sim.dt) + 1
    sim.manual_velocity(DEFAULT_SPEED if forward else -DEFAULT_SPEED)
    sim.manual_offset(0.0, 0.0, 0.0)

S_LEADIN_M = 10.0  # short straight before S-curve only (keeps tractor inside bounds)


def prepend_s_leadin(sim, length: float = S_LEADIN_M):
    """Prefix a straight segment before track start (S-course only)."""
    track = np.asarray(sim.track_vector, dtype=float)
    if len(track) < 2 or length <= 0:
        return
    p0, p1 = track[0], track[1]
    dxy = p1[:2] - p0[:2]
    seg = float(np.hypot(dxy[0], dxy[1]))
    if seg < 1e-6:
        return
    direction = dxy / seg  # geometric path direction (works F and R)
    step = seg
    n = max(1, round(length / step))
    psi = float(p0[3])
    lead = np.zeros((n, 5), dtype=float)
    for i in range(n):
        # points before p0, going toward the S
        k = n - i
        lead[i, 0] = p0[0] - direction[0] * k * step
        lead[i, 1] = p0[1] - direction[1] * k * step
        lead[i, 2] = 0.0  # straight
        lead[i, 3] = psi
    new_track = np.vstack([lead, track])
    new_track[0, 4] = 0.0
    for i in range(1, len(new_track)):
        new_track[i, 4] = new_track[i - 1, 4] + float(
            np.hypot(
                new_track[i, 0] - new_track[i - 1, 0],
                new_track[i, 1] - new_track[i - 1, 1],
            )
        )
    sim.track_vector = new_track

    # Respawn truck at the new start
    psi_2 = float(new_track[0, 3])
    psi_1 = psi_2
    x2, y2 = float(new_track[0, 0]), float(new_track[0, 1])
    x1 = x2 + sim.L2 * np.cos(psi_2) + sim.h * np.cos(psi_1)
    y1 = y2 + sim.L2 * np.sin(psi_2) + sim.h * np.sin(psi_1)
    sim.sim_i = 1
    sim.last_index = 0
    sim.last_c_index = 0
    sim.t[0] = sim.t0
    sim.psi_1[0], sim.psi_2[0] = psi_1, psi_2
    sim.x1[0], sim.y1[0] = x1, y1
    sim.x2[0], sim.y2[0] = x2, y2
    sim.solver.set_initial_value([psi_1, psi_2, x1, y1, x2, y2], sim.t0)
    sim.s = sim.get_error(0)

def load_course(backend, course_idx: int, forward: bool):
    name, q0, qg = COURSES[course_idx]
    apply_easy_params(backend.sim, forward)
    # Backend re-applies q0/qg on every reset (avoids reverse mutating the arrays)
    backend.course = (list(q0), list(qg))
    return name



def start_course(env, backend, course_idx: int, forward: bool):
    """Load course, reset, and (S only) add a short straight lead-in."""
    name = load_course(backend, course_idx, forward)
    obs, info = env.reset()
    if course_idx == 2:  # 3 S-shaped only
        prepend_s_leadin(backend.sim)
        sim = backend.sim
        snap = backend._snapshot(
            np.asarray(sim.s, dtype=np.float32),
            {
                "goal": False,
                "jackknife": False,
                "out_of_bounds": False,
                "times_up": False,
                "fin": False,
                "min_d": sim.min_d,
                "min_psi": sim.min_psi,
                "dist_too_large": False,
                "angle_too_large": False,
                "stop_reason": "",
                "t": float(sim.t0),
            },
        )
        obs = env.mdp.observation(snap)
        info = env.mdp.info(snap)
    return name, obs, info