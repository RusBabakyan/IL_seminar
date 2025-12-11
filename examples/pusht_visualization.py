import matplotlib.pyplot as plt

PUSHT_KEYPOINT_EDGES = [
    (0, 1),
    (1, 2),
    (2, 5),
    (5, 4),
    (4, 3),
    (3, 0),
    (4, 7),
    (7, 6),
    (6, 5),
]


def visualize_pusht_transition(
    batch,
):
    keypoints = batch["observation.environment_state"].detach().cpu().numpy().reshape(-1, 2)
    robot_state = batch["observation.state"].detach().cpu().numpy().reshape(-1)
    action = batch["action"].detach().cpu().numpy().reshape(-1)


    fig, ax = plt.subplots(figsize=(4, 4))

    width, height = (480, 480)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # Flip so the plot matches image coordinates.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("PushT keypoints / state / action")

    # Draw keypoint connections first so markers stay on top.
    for start_idx, end_idx in PUSHT_KEYPOINT_EDGES:
        sx, sy = keypoints[start_idx]
        ex, ey = keypoints[end_idx]
        ax.plot([sx, ex], [sy, ey], color="lightsteelblue", linewidth=1.5)

    ax.scatter(keypoints[:, 0], keypoints[:, 1], c="royalblue", label="env keypoints")

    for idx, (x, y) in enumerate(keypoints):
        ax.text(x + 3, y - 3, str(idx), color="navy", fontsize=7)

    ax.scatter(
        robot_state[0], robot_state[1], c="crimson", marker="x", s=60, label="state"
    )

    ax.scatter(action[0], action[1], c="seagreen", marker="o", s=45, label="action")
    ax.annotate(
        "",
        xy=(action[0], action[1]),
        xytext=(robot_state[0], robot_state[1]),
        arrowprops=dict(arrowstyle="->", color="darkgreen", lw=1.5),
    )

    ax.legend(loc="upper right")
    return fig, ax
