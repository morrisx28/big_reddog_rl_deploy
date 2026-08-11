"""Deploy the mjlab-trained BigRedDog Plus velocity policy on the real robot.

Sibling of ``big_reddog_isaaclab.py`` / ``big_reddog_him_isaaclab.py``: same
Unitree SDK LowCmd/LowState loop and the same ``stand`` / ``sit`` / ``move``
operator workflow. What differs is the policy and how its constants are sourced.

The policy is the ONNX file mjlab exports during training (input ``obs`` ->
output ``actions``, observation normalization baked in), run with onnxruntime
instead of ``torch.jit``. Joint order, default joint angles, action scale and
the whole observation layout -- term order, per-term scales, history length --
come from the metadata embedded in that ONNX, not from the YAML. A deployed
policy therefore cannot drift from the one that was trained; the YAML holds only
hardware and operator settings.

The observation pipeline mirrors ``sim2sim/mujoco_rl.py``, which was validated
against this same policy in MuJoCo. Two details matter and are easy to get
wrong: history is flattened term-major (all frames of term 0, then all frames of
term 1, ...), and after a reset mjlab's CircularBuffer backfills the whole
history with the first frame rather than zero-padding it.

Run under an environment with unitree_sdk2py + onnxruntime + opencv, e.g.::

    conda run -n mujoco-learning python big_reddog_mjlab.py <iface>
"""

import argparse
import pathlib
import sys
import threading
import time
import traceback

import numpy as np
import onnxruntime as ort
import yaml

import gui_teleop
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

NUM_MOTORS = 12
REPO_ROOT = pathlib.Path(__file__).resolve().parent
LOG_DIR = REPO_ROOT / "logs"


def parse_csv_floats(value):
    return np.array([float(x) for x in value.split(",") if x != ""], dtype=np.float32)


class OnnxPolicy:
    """mjlab-exported policy plus the metadata that describes how to feed it."""

    def __init__(self, onnx_path):
        self.path = onnx_path
        self.session = ort.InferenceSession(
            onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_dim = int(self.session.get_inputs()[0].shape[-1])
        self.metadata = self.session.get_modelmeta().custom_metadata_map

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(1, -1)
        (action,) = self.session.run([self.output_name], {self.input_name: obs})
        return np.asarray(action, dtype=np.float32).squeeze(0)


class ObsLayout:
    """Observation terms in the order and scaling the policy's metadata gives.

    The order is the policy's, not ours. mjlab flattens history per term and
    then concatenates terms, so where the term boundaries fall decides where
    every past frame lands -- a hardcoded order scrambles the history with
    nothing raising.
    """

    # Terms this deploy script can build from robot state. A policy asking for
    # anything else (height scan, base linear velocity, ...) is not deployable
    # here and must fail loudly rather than be fed zeros.
    SUPPORTED = (
        "base_ang_vel",
        "projected_gravity",
        "command",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    )

    def __init__(self, policy, num_actions):
        names_csv = policy.metadata.get("observation_names")
        if not names_csv:
            raise ValueError(
                f"{policy.path} carries no 'observation_names' metadata, so the "
                "term order cannot be recovered. Re-export it with a current mjlab.")
        self.names = tuple(n for n in names_csv.split(",") if n)

        unsupported = [n for n in self.names if n not in self.SUPPORTED]
        if unsupported:
            raise ValueError(
                f"policy observation terms {unsupported} cannot be built from "
                f"robot state; this script knows {list(self.SUPPORTED)}")

        self.scales = self._metadata_vector(
            policy, "observation_terms_scale", default=1.0)
        history = self._metadata_vector(
            policy, "observation_terms_history_length", default=1.0)
        if len(set(history)) != 1:
            raise ValueError(
                f"per-term history lengths {history} differ; this script keeps "
                "one shared history buffer")
        self.history_length = max(int(round(history[0])), 1)

        sizes = {
            "base_ang_vel": 3,
            "projected_gravity": 3,
            "command": 3,
            "velocity_commands": 3,
            "joint_pos": NUM_MOTORS,
            "joint_vel": NUM_MOTORS,
            "actions": num_actions,
        }
        self.sizes = tuple(sizes[n] for n in self.names)
        self.one_step_size = sum(self.sizes)

        width = self.one_step_size * self.history_length
        if width != policy.input_dim:
            widths = ", ".join(f"{n}={s}" for n, s in zip(self.names, self.sizes))
            raise ValueError(
                f"assembled observation is {width} wide ({self.one_step_size} x "
                f"{self.history_length} frames) but {policy.path} wants "
                f"{policy.input_dim}. Terms: {widths}.")

    def _metadata_vector(self, policy, key, default):
        raw = policy.metadata.get(key)
        if not raw:
            return [default] * len(self.names)
        values = parse_csv_floats(raw)
        if values.size != len(self.names):
            raise ValueError(
                f"{key} has {values.size} entries but there are "
                f"{len(self.names)} observation terms")
        return [float(v) for v in values]

    def terms(self, ang_vel, gravity_b, cmd, joint_pos_rel, joint_vel, action):
        """Scaled per-step observation terms, in policy order."""
        raw = {
            "base_ang_vel": ang_vel,
            "projected_gravity": gravity_b,
            "command": cmd,
            "velocity_commands": cmd,
            "joint_pos": joint_pos_rel,
            "joint_vel": joint_vel,
            "actions": action,
        }
        return [(raw[n] * s).astype(np.float32)
                for n, s in zip(self.names, self.scales)]


def update_observation_history(obs_history_buffer, obs_list, buffer_size):
    """Roll the per-term history buffer and flatten it the way mjlab does.

    mjlab flattens each term's history with ``reshape(num_envs, -1)``, i.e.
    ``[step0_dims, step1_dims, ...]`` per term, then concatenates terms. The
    ``(buffer_size, one_step)`` buffer split column-wise and flattened row-major
    reproduces exactly that layout.

    Pass ``None`` on the first call: mjlab's ``CircularBuffer`` backfills the
    whole history with the first frame after a reset, so the policy never sees a
    zero-padded past. Starting from zeros instead feeds it an impossible state --
    gravity (0, 0, 0), no joint deviation -- for the first ``buffer_size`` steps.
    """
    current_obs = np.concatenate(obs_list).astype(np.float32)
    if obs_history_buffer is None:
        obs_history_buffer = np.tile(current_obs, (buffer_size, 1))
    else:
        obs_history_buffer = np.roll(obs_history_buffer, shift=-1, axis=0)
        obs_history_buffer[-1] = current_obs

    split_points = np.cumsum([obs.size for obs in obs_list])[:-1]
    feature_groups = np.split(obs_history_buffer, split_points, axis=1)
    obs_vector = np.concatenate([group.flatten() for group in feature_groups])
    return obs_history_buffer, np.clip(obs_vector, -100.0, 100.0)


class Controller:
    def __init__(self, config_file='big_reddog_mjlab.yaml'):
        with open(f"{config_file}", "r") as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

        self.dt = config["dt"]
        self.decimation = config["control_decimation"]
        self.kps = np.array(config["kps"], dtype=np.float32)
        self.kds = np.array(config["kds"], dtype=np.float32)
        self.sit_angles = np.array(config["sit_angles"], dtype=np.float32)
        self.cmd_scale = np.array(config["cmd_scale"], dtype=np.float32)
        self.cmd_init = np.array(config["cmd_init"], dtype=np.float32)
        self.cmd_lower = np.array(
            [config["lin_vel_x_range"][0], config["lin_vel_y_range"][0],
             config["ang_vel_z_range"][0]], dtype=np.float32)
        self.cmd_upper = np.array(
            [config["lin_vel_x_range"][1], config["lin_vel_y_range"][1],
             config["ang_vel_z_range"][1]], dtype=np.float32)

        # Policy constants come from the ONNX, not from this YAML.
        policy_path = config["policy_path"]
        if not pathlib.Path(policy_path).is_absolute():
            policy_path = str(REPO_ROOT / policy_path)
        self.policy = OnnxPolicy(policy_path)

        meta_joints = self.policy.metadata["joint_names"].split(",")
        if meta_joints != list(config["joint_names"]):
            raise ValueError(
                "joint order mismatch between ONNX metadata and config:\n"
                f"  onnx:   {meta_joints}\n  config: {list(config['joint_names'])}")
        self.joint_names = meta_joints

        self.default_angles = parse_csv_floats(
            self.policy.metadata["default_joint_pos"])
        if self.default_angles.size != NUM_MOTORS:
            raise ValueError(
                f"policy has {self.default_angles.size} default joint angles, "
                f"expected {NUM_MOTORS}")

        self.num_actions = int(self.policy.session.get_outputs()[0].shape[-1])
        self.action_scale = parse_csv_floats(self.policy.metadata["action_scale"])
        if self.action_scale.size == 1:
            self.action_scale = np.full(
                self.num_actions, self.action_scale.item(), dtype=np.float32)
        elif self.action_scale.size != self.num_actions:
            raise ValueError(
                f"action_scale has {self.action_scale.size} entries, expected "
                f"{self.num_actions}")

        self.layout = ObsLayout(self.policy, self.num_actions)

        self.low_cmd = unitree_go_msg_dds__LowCmd_()
        self.low_state = None

        self.teleop = gui_teleop.GUITeleop(
            config_init=config["cmd_init"],
            max_lin=config.get("teleop_max_lin", 0.5),
            max_ang=config.get("teleop_max_ang", 0.5))

        self.controller_rt = 0.0
        self.is_running = False

        # thread handling
        self.lowCmdWriteThreadPtr = None

        # state
        self.target_dof_pos = self.default_angles.copy()
        self.qpos = np.zeros(NUM_MOTORS, dtype=np.float32)
        self.qvel = np.zeros(NUM_MOTORS, dtype=np.float32)
        self.qtau = np.zeros(NUM_MOTORS, dtype=np.float32)
        self.quat = np.zeros(4)  # q_w q_x q_y q_z
        self.ang_vel = np.zeros(3)

        self.mode = ''

        # RL related
        self.counter = 0
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.obs_history_buffer = None

        # Evaluation log, one entry per control (50 Hz) step.
        self.log = {k: [] for k in (
            "t", "cmd", "ang_vel", "gravity_b", "joint_pos", "joint_vel",
            "action", "target_dof_pos")}
        self.loop_periods = []

        self.crc = CRC()

        print(f"Loaded policy: {self.policy.path}")
        print(f"  obs terms = {list(self.layout.names)}")
        print(f"  obs width = {self.layout.one_step_size} x "
              f"{self.layout.history_length} = {self.policy.input_dim}")
        print(f"  actions   = {self.num_actions}, scale {self.action_scale[0]}")

    # Public methods
    def Init(self):
        self.InitLowCmd()

        # create publisher #
        self.lowcmd_publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_publisher.Init()

        # create subscriber #
        self.lowstate_subscriber = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_subscriber.Init(self.LowStateMessageHandler, 10)

        # Init default pos #
        self.Start()

        print("Initial Sucess !!!")

    def get_projected_gravity(self, quaternion):
        qw = quaternion[0]
        qx = quaternion[1]
        qy = quaternion[2]
        qz = quaternion[3]

        # world gravity direction [0, 0, -1] expressed in body frame
        gravity_b = np.array([
            -2 * (qx * qz - qw * qy),
            -2 * (qy * qz + qw * qx),
            -(1 - 2 * (qx * qx + qy * qy)),
        ])

        return gravity_b

    def Start(self):
        self.is_running = True
        self.lowCmdWriteThreadPtr = threading.Thread(target=self.LowCmdWrite)
        self.lowCmdWriteThreadPtr.start()

    def ShutDown(self):
        self.is_running = False
        self.teleop.close()
        self.lowCmdWriteThreadPtr.join()

    def InitLowCmd(self):
        self.low_cmd.head[0] = 0xFE
        self.low_cmd.head[1] = 0xEF
        self.low_cmd.level_flag = 0xFF
        self.low_cmd.gpio = 0
        for i in range(NUM_MOTORS):
            self.low_cmd.motor_cmd[i].mode = 0x01  # (PMSM) mode
            self.low_cmd.motor_cmd[i].q = self.sit_angles[i]
            self.low_cmd.motor_cmd[i].kp = 0
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kd = 0
            self.low_cmd.motor_cmd[i].tau = 0

    def LowStateMessageHandler(self, msg: LowState_):
        self.low_state = msg
        self.update_state()

    def stand(self):
        self.controller_rt += self.dt
        ## Get into Default Joint pos ##
        if (self.controller_rt < 6.0):
            # Stand up in first 3 second
            # Total time for standing up or standing down is about 1.2s
            phase = np.tanh(self.controller_rt / 3)
            for i in range(NUM_MOTORS):
                self.low_cmd.motor_cmd[i].q = phase * self.default_angles[i] + (
                    1 - phase) * self.qpos[i]
                self.low_cmd.motor_cmd[i].kp = 40
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].kd = 1.0
                self.low_cmd.motor_cmd[i].tau = 0.0

    def reset_timer(self):
        self.controller_rt = 0.0

    def sit(self):
        self.controller_rt += self.dt
        ## Get into Default Joint pos ##
        if (self.controller_rt < 3.0):
            # Stand up in first 3 second
            # Total time for standing up or standing down is about 1.2s
            phase = np.tanh(self.controller_rt / 1.2)
            for i in range(NUM_MOTORS):
                self.low_cmd.motor_cmd[i].q = phase * self.sit_angles[i] + (
                    1 - phase) * self.qpos[i]
                self.low_cmd.motor_cmd[i].kp = 40
                self.low_cmd.motor_cmd[i].dq = 0.0
                self.low_cmd.motor_cmd[i].kd = 1.0
                self.low_cmd.motor_cmd[i].tau = 0.0

    def move(self):
        # Infer on the very first tick so the history backfills from the reset
        # state, matching how mjlab starts an episode.
        if self.counter % self.decimation == 0:
            self.action = self.step()
            self.target_dof_pos = self.default_angles + self.action * self.action_scale

        for i in range(NUM_MOTORS):
            self.low_cmd.motor_cmd[i].q = self.target_dof_pos[i]
            self.low_cmd.motor_cmd[i].kp = self.kps[i]
            self.low_cmd.motor_cmd[i].dq = 0.0
            self.low_cmd.motor_cmd[i].kd = self.kds[i]
            self.low_cmd.motor_cmd[i].tau = 0.0

        self.counter += 1

    def get_command(self):
        """Teleop command as the policy saw it in training: scaled and clamped."""
        cmd = np.array(self.teleop.get_command(), dtype=np.float32)
        cmd = np.clip(cmd, self.cmd_lower, self.cmd_upper)
        return cmd * self.cmd_scale

    def step(self):
        qpos, qvel, ang_vel, quat = self.get_current_state()
        gravity_b = self.get_projected_gravity(quat)
        cmd = self.get_command()

        obs_list = self.layout.terms(
            np.asarray(ang_vel, dtype=np.float32),
            np.asarray(gravity_b, dtype=np.float32),
            cmd,
            (qpos - self.default_angles).astype(np.float32),
            np.asarray(qvel, dtype=np.float32),
            self.action,
        )
        self.obs_history_buffer, obs_vector = update_observation_history(
            self.obs_history_buffer, obs_list, self.layout.history_length)
        action = self.policy(obs_vector)

        self.log["t"].append(self.counter * self.dt)
        self.log["cmd"].append(cmd.copy())
        self.log["ang_vel"].append(np.array(ang_vel, dtype=np.float32))
        self.log["gravity_b"].append(np.array(gravity_b, dtype=np.float32))
        self.log["joint_pos"].append(qpos.copy())
        self.log["joint_vel"].append(qvel.copy())
        self.log["action"].append(action.copy())
        self.log["target_dof_pos"].append(self.target_dof_pos.copy())

        return action

    def stand_up(self):
        self.mode = 'stand'
        self.reset_timer()

    def sit_down(self):
        self.mode = 'sit'
        self.reset_timer()

    def move_rl(self):
        # A fresh episode: zero the last action and drop the history so the next
        # step backfills it from the current state instead of a stale past.
        self.counter = 0
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.obs_history_buffer = None
        self.target_dof_pos = self.default_angles.copy()
        self.mode = 'move'
        self.reset_timer()

    def update_state(self):
        for i in range(NUM_MOTORS):
            self.qpos[i] = self.low_state.motor_state[i].q
            self.qvel[i] = self.low_state.motor_state[i].dq
            self.qtau[i] = self.low_state.motor_state[i].tau_est

        for i in range(3):
            self.ang_vel[i] = self.low_state.imu_state.gyroscope[i]

        for i in range(4):
            self.quat[i] = self.low_state.imu_state.quaternion[i]

    def get_current_state(self):
        return self.qpos, self.qvel, self.ang_vel, self.quat

    def LowCmdWrite(self):

        while self.is_running:
            step_start = time.perf_counter()
            if self.mode == 'stand':
                self.stand()
            elif self.mode == 'sit':
                self.sit()
            elif self.mode == 'move':
                self.move()
            self.low_cmd.crc = self.crc.Crc(self.low_cmd)
            self.lowcmd_publisher.Write(self.low_cmd)

            elapsed = time.perf_counter() - step_start
            time_until_next_step = self.dt - elapsed
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)
            self.loop_periods.append(time.perf_counter() - step_start)
        self.ResetParam()

    def ResetParam(self):
        self.controller_rt = 0
        self.is_running = False

    # Evaluation
    def summarize(self):
        """Print how the run went: tracking, action headroom, loop timing."""
        if not self.log["t"]:
            print("No policy steps recorded.")
            return
        cmd = np.array(self.log["cmd"])
        ang_vel = np.array(self.log["ang_vel"])
        action = np.array(self.log["action"])
        print(f"\n{len(cmd)} policy steps ({cmd.shape[0] * self.dt * self.decimation:.1f}s)")
        print(f"  cmd  vx {cmd[:, 0].mean():+.3f}  vy {cmd[:, 1].mean():+.3f}"
              f"  wz {cmd[:, 2].mean():+.3f}  (mean)")
        print(f"  gyro wz {ang_vel[:, 2].mean():+.3f}  (mean, tracks cmd wz)")
        print(f"  |action| max {np.abs(action).max():.2f}, mean {np.abs(action).mean():.2f}")
        if self.loop_periods:
            periods = np.array(self.loop_periods) * 1e3
            print(f"  loop period {periods.mean():.2f} ms mean, "
                  f"{periods.max():.2f} ms max (target {self.dt * 1e3:.1f} ms)")

    def save_log(self):
        if not self.log["t"]:
            return None
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        path = LOG_DIR / f"deploy_log_{stamp}.npz"
        np.savez(path, **{k: np.array(v) for k, v in self.log.items()},
                 default_angles=self.default_angles,
                 joint_names=np.array(self.joint_names))
        print(f"Wrote {path}")
        return path

    def plot_log(self):
        if not self.log["t"]:
            return
        # Lazy: the robot-side run must not need matplotlib.
        import matplotlib.pyplot as plt

        t = np.array(self.log["t"])
        cmd = np.array(self.log["cmd"])
        ang_vel = np.array(self.log["ang_vel"])
        gravity_b = np.array(self.log["gravity_b"])
        joint_pos = np.array(self.log["joint_pos"])
        action = np.array(self.log["action"])

        fig = plt.figure(figsize=(16, 10))

        plt.subplot(2, 2, 1)
        plt.plot(t, ang_vel[:, 2], label="gyro wz")
        plt.plot(t, cmd[:, 2], "--", label="cmd wz")
        plt.title("Yaw Rate Tracking", fontsize=10, pad=10)
        plt.legend()
        plt.grid()

        plt.subplot(2, 2, 2)
        for i, name in enumerate(("x", "y", "z")):
            plt.plot(t, gravity_b[:, i], label=f"gravity_b {name}")
        plt.title("Projected Gravity", fontsize=10, pad=10)
        plt.legend()
        plt.grid()

        plt.subplot(2, 2, 3)
        for i in range(1, NUM_MOTORS, 3):  # thigh joints
            plt.plot(t, joint_pos[:, i], label=self.joint_names[i])
        plt.title("Thigh Joint Positions", fontsize=10, pad=10)
        plt.legend()
        plt.grid()

        plt.subplot(2, 2, 4)
        for i in range(1, NUM_MOTORS, 3):
            plt.plot(t, action[:, i], label=self.joint_names[i])
        plt.title("Policy Actions (thigh)", fontsize=10, pad=10)
        plt.legend()
        plt.grid()

        plt.tight_layout()
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(LOG_DIR / "deploy_history.png", dpi=200)
        plt.show()
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("iface", nargs="?", default="lo",
                        help="network interface for the DDS channel factory")
    parser.add_argument("--config", default="big_reddog_mjlab.yaml")
    parser.add_argument("--plot", action="store_true",
                        help="plot the run history on exit (needs matplotlib)")
    args = parser.parse_args()

    print("WARNING: Please ensure there are no obstacles around the robot while running this example.")
    input("Press Enter to continue...")

    ChannelFactoryInitialize(1, args.iface)

    controller = Controller(config_file=args.config)
    controller.Init()

    command_dict = {
        "stand": controller.stand_up,
        "sit": controller.sit_down,
        "move": controller.move_rl,
    }

    while True:
        try:
            cmd = input("CMD :")
            if cmd in command_dict:
                command_dict[cmd]()
            elif cmd == "exit":
                controller.ShutDown()
                controller.summarize()
                controller.save_log()
                if args.plot:
                    controller.plot_log()
                break

        except Exception as e:
            traceback.print_exc()
            break
    sys.exit(0)
