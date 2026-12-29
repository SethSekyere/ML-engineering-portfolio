
import base64
import random

import imageio
import IPython
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import tensorflow as tf
from IPython.display import display


# ---------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------

SEED = 0
MINIBATCH_SIZE = 64
TAU = 1e-3
E_DECAY = 0.995
E_MIN = 0.01

# Set the random seed for reproducible Python random operations.
random.seed(SEED)


# ---------------------------------------------------------------------
# Experience replay
# ---------------------------------------------------------------------



def get_experiences(memory_buffer):
    """
    Sample a mini-batch of experiences from the replay buffer.

    Each experience contains the state, action, reward, next state,
    and termination flag. The sampled values are converted into
    TensorFlow tensors for neural network training.

    Args:
        memory_buffer (deque):
            Replay buffer containing Experience namedtuples.

    Returns:
        tuple:
            TensorFlow tensors containing states, actions, rewards,
            next states, and termination flags.
    """

    # Randomly sample experiences from replay memory.
    experiences = random.sample(
        memory_buffer,
        k=MINIBATCH_SIZE
    )

    # Convert sampled experiences into TensorFlow tensors.
    states = tf.convert_to_tensor(
        np.array([e.state for e in experiences]),
        dtype=tf.float32
    )

    actions = tf.convert_to_tensor(
        np.array([e.action for e in experiences]),
        dtype=tf.int32
    )

    rewards = tf.convert_to_tensor(
        np.array([e.reward for e in experiences]),
        dtype=tf.float32
    )

    next_states = tf.convert_to_tensor(
        np.array([e.next_state for e in experiences]),
        dtype=tf.float32
    )

    terminated_vals = tf.convert_to_tensor(
        np.array([e.terminated for e in experiences]),
        dtype=tf.float32
    )

    return (
        states,
        actions,
        rewards,
        next_states,
        terminated_vals
    )





def check_update_conditions(t, num_steps_upd, memory_buffer):
    """
    Determine whether the agent is ready for a learning update.

    A learning update is performed when:
    1. The current time step reaches the configured update interval.
    2. The replay buffer contains at least one full minibatch.

    Args:
        t (int):
            Current environment time step.

        num_steps_upd (int):
            Number of time steps between learning updates.

        memory_buffer (deque):
            Replay buffer containing the agent's experiences.

    Returns:
        bool:
            True if both update conditions are satisfied;
            otherwise, False.
    """

    return (
        (t + 1) % num_steps_upd == 0
        and len(memory_buffer) >= MINIBATCH_SIZE
    )


# ---------------------------------------------------------------------
# Exploration strategy
# ---------------------------------------------------------------------

def get_new_eps(epsilon):
    """
    Decay the exploration rate used by the epsilon-greedy policy.

    Epsilon gradually decreases according to the configured decay
    rate but never falls below the minimum exploration threshold.

    Args:
        epsilon (float):
            Current exploration rate.

    Returns:
        float:
            Updated exploration rate.
    """

    return max(E_MIN, E_DECAY * epsilon)


def get_action(q_values, epsilon=0.0):
    """
    Select an action using an epsilon-greedy policy.

    The agent chooses between exploration and exploitation:
    - Exploration: Select a random action with probability epsilon.
    - Exploitation: Select the action with the highest predicted Q-value
      with probability 1 - epsilon.

    Args:
        q_values (tf.Tensor):
            Q-values predicted by the Q-network. For LunarLander,
            the expected shape is [1, 4].

        epsilon (float):
            Current exploration rate.

    Returns:
        int:
            Selected action. LunarLander actions are integers
            from 0 to 3.
    """

    if random.random() > epsilon:
        return int(np.argmax(q_values.numpy()[0]))

    return random.randrange(4)


# ---------------------------------------------------------------------
# Target network updates
# ---------------------------------------------------------------------

def update_target_network(q_network, target_q_network):
    """
    Update the target network using a soft update.

    The target network's weights are gradually adjusted toward
    the weights of the main Q-network using:

        w_target = TAU * w + (1 - TAU) * w_target

    Args:
        q_network (tf.keras.Model):
            Main Q-network whose weights are used as the reference.

        target_q_network (tf.keras.Model):
            Target Q-network whose weights are updated.
    """

    for target_weights, q_net_weights in zip(
        target_q_network.weights,
        q_network.weights
    ):
        target_weights.assign(
            TAU * q_net_weights + (1.0 - TAU) * target_weights
        )


# ---------------------------------------------------------------------
# Training performance visualization
# ---------------------------------------------------------------------

def plot_history(point_history, **kwargs):
    """
    Visualize episode scores and their moving average.

    The function can display the complete score history, the
    moving average, or both. Optional arguments allow the plotted
    episode range and moving-average window to be customized.

    Args:
        point_history (list):
            Total episode scores collected during training.

        **kwargs:
            Optional plotting parameters:
            - window_size (int): Moving-average window size.
              Defaults to 10% of the available episode history,
              with a minimum of one.
            - lower_limit (int): First episode index to display.
            - upper_limit (int): Last episode index to display.
            - plot_rolling_mean_only (bool): Display only the
              moving average.
            - plot_data_only (bool): Display only episode scores.
    """

    lower_limit = kwargs.get("lower_limit", 0)
    upper_limit = kwargs.get("upper_limit", len(point_history))

    points = point_history[lower_limit:upper_limit]
    episode_num = range(lower_limit, upper_limit)

    window_size = kwargs.get(
        "window_size",
        max(1, len(points) // 10)
    )

    if window_size < 1:
        raise ValueError("window_size must be at least 1.")

    plot_rolling_mean_only = kwargs.get(
        "plot_rolling_mean_only", False
    )

    plot_data_only = kwargs.get("plot_data_only", False)

    rolling_mean = (
        pd.Series(points)
        .rolling(window=window_size)
        .mean()
    )

    plt.figure(figsize=(10, 7), facecolor="white")

    if plot_data_only:
        plt.plot(episode_num, points, linewidth=1, color="cyan")

    elif plot_rolling_mean_only:
        plt.plot(
            episode_num,
            rolling_mean,
            linewidth=2,
            color="magenta"
        )

    else:
        plt.plot(episode_num, points, linewidth=1, color="cyan")
        plt.plot(
            episode_num,
            rolling_mean,
            linewidth=2,
            color="magenta"
        )

    ax = plt.gca()
    ax.set_facecolor("black")

    plt.grid()
    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Total Points", fontsize=14)

    y_num_format = mticker.StrMethodFormatter("{x:,}")
    ax.yaxis.set_major_formatter(y_num_format)

    plt.show()


# ---------------------------------------------------------------------
# Environment interaction visualization
# ---------------------------------------------------------------------

def display_table(current_state, action, next_state, reward, done):
    """
    Display a structured comparison of two consecutive environment states.

    The table presents the current state, selected action, next state,
    received reward, and episode termination status. It also includes
    derived measurements such as distance from the landing pad,
    velocity magnitude, and absolute tilt angle.

    Args:
        current_state (numpy.ndarray):
            Environment observation before the selected action.

        action (int):
            Action selected by the agent:
            - 0: Do nothing.
            - 1: Fire right engine.
            - 2: Fire main engine.
            - 3: Fire left engine.

        next_state (numpy.ndarray):
            Environment observation after the action.

        reward (float):
            Reward returned by the environment.

        done (bool):
            Indicates whether the episode has terminated.
    """

    state_vector_col_name = "State Vector"
    derived_col_name = (
        "Derived from the State Vector "
        "(the closer to zero, the better)"
    )

    def add_derived_info(state):
        """Append derived measurements to an environment state."""

        return np.hstack([
            state,
            np.sqrt(state[0] ** 2 + state[1] ** 2),
            np.sqrt(state[2] ** 2 + state[3] ** 2),
            np.abs(state[4])
        ])

    modified_current_state = add_derived_info(current_state)
    modified_next_state = add_derived_info(next_state)

    states = np.vstack([
        modified_current_state,
        modified_next_state,
        modified_next_state - modified_current_state
    ]).T

    def get_state(idx, dtype=np.float32):
        """Return the current and next values for a state variable."""

        return dict(zip(
            ["Current State", "Next State"],
            states[idx].astype(dtype)
        ))

    action_labels = [
        "Do nothing",
        "Fire right engine",
        "Fire main engine",
        "Fire left engine"
    ]

    table = pd.DataFrame({
        ("", "", ""): {
            "Action": action_labels[action],
            "Reward": reward,
            "Episode Terminated": done
        },

        (state_vector_col_name, "Coordinate", "X (Horizontal)"):
            get_state(0),

        (state_vector_col_name, "Coordinate", "Y (Vertical)"):
            get_state(1),

        (state_vector_col_name, "Velocity", "X (Horizontal)"):
            get_state(2),

        (state_vector_col_name, "Velocity", "Y (Vertical)"):
            get_state(3),

        (state_vector_col_name, "Tilting", "Angle"):
            get_state(4),

        (state_vector_col_name, "Tilting", "Angular Velocity"):
            get_state(5),

        (state_vector_col_name, "Ground contact", "Left Leg?"):
            get_state(6, bool),

        (state_vector_col_name, "Ground contact", "Right Leg?"):
            get_state(7, bool),

        (derived_col_name, "Distance from landing pad", ""):
            get_state(8),

        (derived_col_name, "Velocity", ""):
            get_state(9),

        (derived_col_name, "Tilting Angle (absolute value)", ""):
            get_state(10)
    })

    display(
        table
        .fillna("")
        .reindex([
            "Current State",
            "Action",
            "Next State",
            "Reward",
            "Episode Terminated"
        ])
        .style
        .map(lambda value: "background-color: grey" if value == "" else "")
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("border", "1px solid grey"),
                    ("text-align", "center")
                ]
            },
            {
                "selector": "tbody td",
                "props": [
                    ("border", "1px solid grey"),
                    ("text-align", "center")
                ]
            }
        ])
    )


# ---------------------------------------------------------------------
# Video utilities
# ---------------------------------------------------------------------

def embed_mp4(filename):
    """
    Embed an MP4 video directly in a Jupyter notebook.

    Args:
        filename (str):
            Path to the MP4 video file.

    Returns:
        IPython.display.HTML:
            HTML video element containing the embedded video.
    """

    with open(filename, "rb") as video_file:
        video = video_file.read()

    encoded_video = base64.b64encode(video).decode()

    video_tag = f"""
    <video width="840" height="480" controls>
        <source src="data:video/mp4;base64,{encoded_video}"
                type="video/mp4">
        Your browser does not support the video tag.
    </video>
    """

    return IPython.display.HTML(video_tag)




def create_video(filename, env, q_network, fps=30):
    """
    Record the trained agent interacting with the Gymnasium environment.

    The agent follows a greedy policy, selecting the action with
    the highest predicted Q-value at each time step. Rendered
    environment frames are collected and saved as a video.

    Args:
        filename (str):
            Output video path, including the file extension.

        env:
            Gymnasium environment initialized with render_mode="rgb_array".

        q_network (tf.keras.Model):
            Trained Q-Network used to estimate action values.

        fps (int):
            Frames per second for the output video.
    """

    with imageio.get_writer(filename, fps=fps) as video:

        # Reset the environment and retrieve the initial observation.
        state, info = env.reset()

        # Capture the initial environment frame.
        frame = env.render()
        video.append_data(frame)

        terminated = False
        truncated = False

        # Run the trained agent until the episode ends.
        while not (terminated or truncated):

            # Prepare the state for the Q-Network.
            state_input = np.expand_dims(state, axis=0)

            # Select the action with the highest predicted Q-value.
            q_values = q_network(state_input)
            action = int(np.argmax(q_values.numpy()[0]))

            # Execute the selected action.
            state, reward, terminated, truncated, info = env.step(action)

            # Capture and append the resulting environment frame.
            frame = env.render()
            video.append_data(frame)
