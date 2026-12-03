"""
SIMPLE: SIMulation-based Policy Learning and Evaluation

Teleoperation using the decoupled whole-body control policy from decoupled_wbc.

Copyright (c) 2025 Songlin Wei and Contributors
Licensed under the terms in LICENSE file.
"""

from __future__ import annotations

import enum
import typer
from typing_extensions import Annotated, TYPE_CHECKING
import gymnasium as gym
import numpy as np
import simple.envs as _  # import all envs

if TYPE_CHECKING:
    from simple.envs.sonic_loco_manip import SonicLocoManipEnv

# from simple.agents.pico_decoupled_agent import PicoDecoupledAgent  # PICO (XRoboToolkit)
from simple.agents.vuer_decoupled_agent import VuerDecoupledAgent
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
from simple.robots.g1_sonic import G1Sonic

import json
import os
os.environ["_TYPER_STANDARD_TRACEBACK"] = "1"

import time
import tyro
from datetime import datetime
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Episode recording state machine
# ---------------------------------------------------------------------------

class RecordingState(enum.Enum):
    WAITING_FOR_LANDING = "waiting_for_landing"
    RECORDING = "recording"
    EPISODE_DONE = "episode_done"


LIFT_THRESHOLD = 0.10  # metres above initial target z to end episode


def _save_episode_env_config(exporter, task, episode_index: int):
    """Write the task state_dict as environment_config into episodes.jsonl."""
    from simple.utils import NumpyArrayEncoder
    meta_file = exporter.root / "meta" / "episodes.jsonl"
    if not meta_file.exists():
        return
    with open(meta_file, "r") as f:
        lines = [json.loads(line) for line in f]
    env_conf = task.state_dict()
    lines[episode_index]["environment_config"] = json.dumps(env_conf, cls=NumpyArrayEncoder)
    with open(meta_file, "w") as f:
        for entry in lines:
            f.write(json.dumps(entry) + "\n")


def _prompt_task_instruction(default_instruction: str) -> str:
    """Ask the operator to confirm/override the task instruction that will be
    recorded with every frame of this session. Enter alone keeps the default."""
    answer = input(f"[Record] Instrução da tarefa [{default_instruction}]: ").strip()
    task_prompt = answer if answer else default_instruction
    print(f'[Record] Usando instrução: "{task_prompt}"')
    return task_prompt


def _write_session_metadata(
    run_save_dir: str,
    operator: str,
    session_ts: str,
    env_id: str,
    dr_level: int,
    sim_mode: str,
    task_prompt: str,
):
    """Write the initial session metadata.json, tracking pipeline status
    (raw_captured -> uploaded -> rendered) separately from the LeRobot-native
    meta/info.json (which Gr00tDataExporter owns and shouldn't be hand-edited)."""
    import socket
    metadata = {
        "schema_version": 1,
        "operator": operator,
        "session_timestamp": session_ts,
        "env_id": env_id,
        "dr_level": dr_level,
        "task_prompt": task_prompt,
        "status": "raw_captured",
        "num_episodes": None,
        "created_at_utc": datetime.utcnow().isoformat() + "Z",
        "sim_mode": sim_mode,
        "hostname": socket.gethostname(),
    }
    with open(os.path.join(run_save_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def _finalize_session_metadata(run_save_dir: str, episodes_saved: int):
    """Patch num_episodes/finished_at_utc into metadata.json on exit (normal
    completion or interruption), so a partial session still has an honest
    episode count for the pre-upload validator to check."""
    meta_path = os.path.join(run_save_dir, "metadata.json")
    if not os.path.exists(meta_path):
        return
    with open(meta_path, "r") as f:
        metadata = json.load(f)
    metadata["num_episodes"] = episodes_saved
    metadata["finished_at_utc"] = datetime.utcnow().isoformat() + "Z"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)


def _init_exporter(save_dir: str, task_prompt: str, robot_model, obj_names: list[str], joint_names: list[str], operator: str):
    """Create a Gr00tDataExporter for LeRobot-format recording."""
    from decoupled_wbc.data.exporter import Gr00tDataExporter, DataCollectionInfo
    from decoupled_wbc.data.utils import get_dataset_features, get_modality_config

    features = get_dataset_features(robot_model)
    features["observation.state"]["names"] = joint_names # state joint names
    modality_config = get_modality_config(robot_model)

    # # Add torso RPY command feature (3D: roll, pitch, yaw)
    # features["observation.torso_rpy_command"] = {
    #     "dtype": "float64",
    #     "shape": (3,),
    #     "names": ["roll", "pitch", "yaw"],
    # }

    # Add object poses feature: each object has 7D (pos xyz + quat wxyz)
    num_objects = len(obj_names)
    if num_objects > 0:
        obj_names_flat = []
        for name in obj_names:
            for suffix in ["pos_x", "pos_y", "pos_z", "quat_w", "quat_x", "quat_y", "quat_z"]:
                obj_names_flat.append(f"{name}.{suffix}")
        features["observation.object_poses"] = {
            "dtype": "float64",
            "shape": (num_objects * 7,),
            "names": obj_names_flat,
        }

    exporter = Gr00tDataExporter.create(
        save_root=save_dir,
        fps=50,
        features=features,
        modality_config=modality_config,
        task=task_prompt,
        data_collection_info=DataCollectionInfo(teleoperator_username=operator),
    )
    return exporter


def _object_poses_schema(task, obj_names: list[str]) -> list[str]:
    """Names for the fixed `observation.object_poses` schema. For tasks whose
    tracked-object count is stochastic per reset (currently `shelf_group`),
    returns a *fixed*, padded name list sized to the task's true upper bound
    (`ShelfGroupDRCfg.max_total_count()`) so every episode in a recording
    session writes the same feature shape -- frames for objects absent this
    episode are zero-padded (see `_build_frame`). This is a hard constraint
    of the underlying LeRobot dataset format (one fixed `features` schema per
    save_dir, not per episode), not something a per-reset schema rebuild could
    work around. For every other task (fixed object count), this is just
    `obj_names` from the first reset, unchanged from prior behavior."""
    shelf_group_dr = task.dr.get_randomizer("shelf_group")
    if shelf_group_dr is None:
        return obj_names
    max_count = shelf_group_dr.cfg.max_total_count()
    return [f"target_{i}" for i in range(max_count)]


def _build_frame(agent, obj_names: list[str], observation, privileged_info, action):
    """Assemble one recording frame from current sim state and agent caches."""
    proprio = privileged_info["proprio"]
    rm = agent._dwbc_robot_model

    # action: 43-DOF target q in robot_model joint order
    # NOTE: joint matches with rm.joint_names
    action_q = rm.get_configuration_from_actuated_joints(
        body_actuated_joint_values=action["target_q"],
        left_hand_actuated_joint_values=action["left_hand_q"], # natural order: thumb/index/middle
        right_hand_actuated_joint_values=action["right_hand_q"],
    )

    # # Extract torso RPY command directly from waist joints (waist_yaw, waist_roll, waist_pitch)
    # # These three joints fully determine the torso orientation relative to pelvis
    # waist_indices = rm.get_joint_group_indices("waist")
    # torso_rpy_command = action_q[waist_indices]

    mjcf_to_natural_order = lambda q: np.concatenate([q[:3], q[5:7], q[3:5]])
    proprio_q = rm.get_configuration_from_actuated_joints(
        body_actuated_joint_values=proprio["body_q"],
        left_hand_actuated_joint_values=mjcf_to_natural_order(proprio["left_hand_q"]),
        right_hand_actuated_joint_values=mjcf_to_natural_order(proprio["right_hand_q"]),
    )
    proprio_joints = dict(zip(rm.joint_names, proprio_q))
    from simple.robots.g1_sonic import WHOLE_BODY_JOINTS
    assert np.allclose(observation["joint_qpos"], np.array([proprio_joints[joint] for joint in WHOLE_BODY_JOINTS], dtype=np.float32))

    frame = {
        "observation.images.ego_view": observation["head_stereo_left"],
        "observation.state": np.asarray(observation["joint_qpos"], dtype=np.float64), # obs_state
        "observation.eef_state": np.asarray(action["action_eef"], dtype=np.float64), # FIXME
        "action": np.asarray(action_q, dtype=np.float64),
        "action.eef": np.asarray(action["action_eef"], dtype=np.float64), # 1-cycle delayed teleop eef
        "observation.img_state_delta": np.array([0.0], dtype=np.float32), # FIXME
        "teleop.navigate_command": np.asarray(
            action["navigate_cmd"],
            dtype=np.float64
        ),
        "teleop.base_height_command": np.asarray(
            action["base_height_command"],
            dtype=np.float64
        ),
        "observation.base_pose": np.asarray(
            proprio["floating_base_pose"], 
            dtype=np.float64
        ),
        "observation.base_vel": np.asarray(
            proprio["floating_base_vel"],
            dtype=np.float64
        ),
    }

    # Object poses: concatenate all object (pos + quat) in schema order.
    # `obj_names` is the *fixed* per-session schema (see _object_poses_schema);
    # objects absent this episode (stochastic per-reset count, e.g. shelf_group)
    # are zero-padded rather than shifting/shrinking the feature shape.
    if obj_names:
        zeros7 = np.zeros(7, dtype=np.float64)
        obj_poses = [
            np.asarray(privileged_info[name], dtype=np.float64) if name in privileged_info else zeros7
            for name in obj_names
        ]
        frame["observation.object_poses"] = np.concatenate(obj_poses).astype(np.float64)

    return frame


def _load_sonic_config() -> dict:
    config = tyro.cli(SimLoopConfig, config=(tyro.conf.ConsolidateSubcommandArgs,), args=[])
    sonic_config = config.load_wbc_yaml()
    sonic_config["ENV_NAME"] = "simple"
    return sonic_config

def main(
    env_id: Annotated[str, typer.Argument()] = "simple/G1WholebodyBendPick-v1",
    target: str | None = None,
    sim_mode: Annotated[str, typer.Option()] = "mujoco",
    headless: Annotated[bool, typer.Option()] = False,
    max_episode_steps: Annotated[int, typer.Option()] = 30000,
    render_hz: Annotated[int, typer.Option()] = 50,
    data_format: Annotated[str, typer.Option()] = "lerobot",
    save_dir: Annotated[str, typer.Option()] = "data/teleop_decoupled_wbc",
    num_episodes: Annotated[int, typer.Option()] = 100,
    shard_size: Annotated[int, typer.Option()] = 100,
    dr_level: Annotated[int, typer.Option()] = 0,
    record: Annotated[bool, typer.Option()] = False,
    operator: Annotated[str, typer.Option(envvar="SIMPLE_OPERATOR")] = os.getenv("USER", "unknown"),
    industrial_material: Annotated[bool, typer.Option()] = False,
    pick_hand: Annotated[str, typer.Option(help="left|right|both|random — pins the pick hand for tasks that support it (e.g. the mirror-table task); ignored elsewhere")] = "random",
    target_side: Annotated[str, typer.Option(help="left|right|random — pins the delivery table side for tasks that support it; ignored elsewhere")] = "random",
    unity: Annotated[bool, typer.Option()] = False,
    unity_host: Annotated[str, typer.Option()] = "0.0.0.0",
    unity_port: Annotated[int, typer.Option()] = 8765,
    unity_export_dir: Annotated[str, typer.Option()] = "data/unity_scene",
    unity_publish_hz: Annotated[float, typer.Option()] = 60.0,
    unity_ice_host: Annotated[str, typer.Option()] = "",
    unity_unordered: Annotated[bool, typer.Option()] = False,
    unity_teleop: Annotated[bool, typer.Option()] = False,
    unity_wrist_correction: Annotated[bool, typer.Option()] = True,
    unity_body_frame_rotation: Annotated[bool, typer.Option()] = True,
    unity_grip_offset: Annotated[str, typer.Option()] = "",
):
    assert sim_mode in ["mujoco"], f"Invalid sim_mode {sim_mode} for teleop."
    # Without --unity there is no channel to carry the operator's poses, so
    # the agent would hold its rest pose forever with nothing to explain why.
    assert not (unity_teleop and not unity), (
        "--unity-teleop needs --unity: the tracker channel that carries the "
        "operator's poses is opened by the Unity bridge."
    )

    # Where on the controller body the operator's wrist sits. Parsed here, with
    # the other argument checks, so a typo fails before the environment is built
    # rather than once the scene has loaded and the headset is already on.
    from simple.teleop.unity.streamer import parse_grip_offset

    grip_offset = parse_grip_offset(unity_grip_offset)
    if any(grip_offset):
        print(f"[unity] grip offset {grip_offset} m, in controller axes")
    sim_cnt = 0

    sonic_config = _load_sonic_config()

    print(f"Creating environment: {env_id}")
    env = gym.make(
        env_id,
        sim_mode=sim_mode,
        render_hz=render_hz,
        physics_dt=sonic_config["SIMULATE_DT"],
        headless=headless,
        max_episode_steps=max_episode_steps,
        sonic_config=sonic_config,
        target=target,
        dr_level=dr_level,
        industrial_material=industrial_material,
        pick_hand=pick_hand,
        target_side=target_side,
    )
    sonic_env: SonicLocoManipEnv = env.unwrapped  # type: ignore
    task = sonic_env.task
    robot = task.robot
    assert sonic_env.spec is not None
    assert isinstance(robot, G1Sonic)

    # The Unity client can act as the XR frontend for input as well as for
    # rendering. The source is created first because both the agent (which
    # reads from it) and the bridge (which feeds it) need the same one.
    unity_source = None
    if unity_teleop:
        from simple.agents.unity_decoupled_agent import UnityDecoupledAgent
        from simple.teleop.unity.streamer import UnityTrackerSource

        unity_source = UnityTrackerSource(grip_offset=grip_offset)
        agent = UnityDecoupledAgent(
            robot,
            unity_source,
            wrist_correction=unity_wrist_correction,
            body_frame_rotation=unity_body_frame_rotation,
        )
    else:
        agent = VuerDecoupledAgent(robot)
    agent.num_episodes = num_episodes

    # --- Recording setup ---
    exporter = None
    rec_state = RecordingState.WAITING_FOR_LANDING
    initial_target_z = None
    episodes_saved = 0
    control_decimal =  int(1/ sonic_config["SIMULATE_DT"]/render_hz)
    control_dt = control_decimal * robot.sim_dt  # = 0.02 s (50 Hz)

    def _on_episode_reset():
        """Put the robot in a usable state: on its feet, balancing, arms parked.

        This used to run only under --record, which conflated two unrelated
        things. Recording decides whether frames reach the disk. None of what
        follows has anything to do with that: it releases the elastic band,
        resets the WBC pipeline and engages the lower-body RL policy.

        Without it the robot is half configured -- no balance policy, so it
        collapses as soon as the viewer opens, then hangs from the band. The
        teleop path then appears broken no matter which buttons the operator
        presses, because get_action returns the band command and never reaches
        the teleop one.

        The `origin/industrial_env` branch reached the same conclusion
        independently and generalized it the same way, which is reassuring
        about the diagnosis.

        The suspend-then-drop sequence below is left intact rather than
        deleted: it is working code, and a future mode that wants a visible
        landing animation will want it back. It simply has no business
        deciding whether teleoperation works.

        The teleop policy stays deactivated on purpose. The upper body holds
        its default pose until the operator presses the activation button,
        which is what stops the arms snapping to wherever the controllers
        happen to be at connection time.
        """
        if robot.elastic_band is not None:
            robot.elastic_band.enable = False
        agent._dropping = False
        # Reset the entire WBC pipeline (upper-body interpolation, teleop policy,
        # lower-body RL history) so the robot starts from the default pose.
        # The teleop policy is deactivated — upper body holds default pose
        # until the operator presses the Pico activation button.
        agent.reset_policy()
        # Engage the RL lower-body policy so the robot actively stabilizes
        agent._wbc_policy.lower_body_policy.use_policy_action = True
        # Print the spatialDR initial pose
        """ obs = robot.prepare_obs()
        print("\n=" * 60)
        print("[SpatialDR] Robot initial pose after reset", datetime.now().strftime("%-H:%M:%S"), sim_cnt)
        print("-" * 60)
        print(f"  base_pose (qpos[:7]): {obs['floating_base_pose']}")
        print("=" * 60)
        print("[Record] Episode reset: elastic band skipped, policy reset to initial pose")
        print("[Record] Upper body tracking PAUSED — align arms then press activation button") """

        # Per-episode goal HUD streamed to the headset. Only tasks that expose
        # `required_counts` (quantities that vary per episode) show anything;
        # every other task keeps the plain view.
        counts = getattr(task, "required_counts", None)
        agent.hud_lines = (
            [
                f"{counts['drivers']} Chaves",
                f"{counts['screws']} Parafusos",
            ]
            if counts
            else []
        )

    # stabilized_printed = False
    step_pbar = None  # Progress bar for current recording episode

    # Initialize telemetry
    from decoupled_wbc.control.utils.telemetry import Telemetry
    telemetry = Telemetry(window_size=100)

    # FIXME DEBUG
    # env.unwrapped._telemetry = telemetry
    # env.unwrapped.mujoco._telemetry = telemetry

    observation, privileged_info = env.reset()
    _on_episode_reset()

    # Read obj_names after first reset so layout is populated by domain randomization.
    obj_names = list(sonic_env.mujoco.mj_objects.keys())
    # Fixed per-session schema for observation.object_poses (see _object_poses_schema):
    # equal to obj_names for fixed-object-count tasks (unchanged prior behavior),
    # but a padded upper-bound list for tasks with a stochastic per-reset object
    # count (currently shelf_group), so every episode's frames share one shape.
    obj_names_schema = _object_poses_schema(task, obj_names)

    # Optional Unity frontend: renders the scene as real geometry in the headset
    # instead of a video feed of Mujoco's render. It only reads state, so it is
    # independent of the agent and of recording.
    #
    # Built after the first reset on purpose: update_layout() compiles mjModel,
    # and reset() is what calls it.
    unity_bridge = None
    if unity:
        from simple.teleop.unity.bridge import UnityRenderBridge

        # Count what Unity sends on its own channel. Both channels open, but
        # opening is DCEP control traffic -- it says nothing about whether data
        # messages cross. If this stays at zero too, nothing is flowing in
        # either direction and the state channel is not the thing at fault.
        tracker_seen = {"n": 0}

        def _on_tracker(message):
            tracker_seen["n"] += 1
            if unity_source is not None:
                unity_source.feed(message)
            if tracker_seen["n"] in (1, 50, 500):
                size = len(message) if hasattr(message, "__len__") else "?"
                print(f"[Unity] tracker: {tracker_seen['n']} mensagens recebidas "
                      f"(ultima: {size} bytes)")

        unity_bridge = UnityRenderBridge(
            sonic_env.mujoco,
            on_tracker=_on_tracker,
            out_dir=unity_export_dir,
            host=unity_host,
            port=unity_port,
            publish_hz=unity_publish_hz,
            ice_host=unity_ice_host or None,
            # Unity's WebRTC was not observed to deliver anything on an
            # unordered channel; the flag is here to retest that.
            channel_ordered=not unity_unordered,
        )
        print(
            f"[Unity] cena exportada em {unity_export_dir} "
            f"(scene_id 0x{unity_bridge.scene_id:08x}); "
            f"aguardando cliente em ws://{unity_host}:{unity_port}"
        )

    if record:
        session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_save_dir = (
            f"{os.path.abspath(save_dir)}/{sonic_env.spec.id}/level-{dr_level}"
            f"/sessions/{session_ts}__{operator}"
        )
        task_prompt = _prompt_task_instruction(task.instruction)
        exporter = _init_exporter(
            run_save_dir,
            task_prompt,
            agent._dwbc_robot_model,
            obj_names_schema,
            robot.joint_names,
            operator,
        )
        _write_session_metadata(run_save_dir, operator, session_ts, sonic_env.spec.id, dr_level, sim_mode, task_prompt)
        print(f"\n[Record] Exporter initialized, saving to {run_save_dir}")
        print(f"[Record] observation.object_poses schema: {len(obj_names_schema)} slots ({obj_names_schema})")
        print(f"[Record] First episode has {len(obj_names)} live objects: {obj_names}")

    try:
        while True:
            step_start = time.monotonic()

            data_frame = {}

            with telemetry.timer("agent.get_action"):
                action = agent.get_action(observation, instruction=task.instruction, privileged_info=privileged_info)
            
            data_frame["observation"] = observation.copy()
            data_frame["action"] = action.copy()
            data_frame["privileged_info"] = privileged_info.copy()

            with telemetry.timer("env.step"):
                # synced_proprio = info.copy()  # capture sim state before action for recording
                # for _ in range(int(control_dt / robot.sim_dt)):
                observation, reward, terminated, truncated, privileged_info = env.step(action)

            # if "proprio" in info:
            #     agent.publish_low_state(info["proprio"])

            # Live tote-location HUD -- ground-fall discard check scans every
            # live tote (tote_location_counts), while the on-screen counts
            # shown to the operator are restricted to the episode's target
            # tote (target_tote_location_counts), if the task exposes it.
            # No-op for tasks that expose neither.
            tote_counts_fn = getattr(task, "tote_location_counts", None)
            target_counts_fn = getattr(task, "target_tote_location_counts", tote_counts_fn)
            tote_fell = False
            if tote_counts_fn is not None:
                tote_counts = tote_counts_fn(mujoco_env=sonic_env.mujoco)
                tote_fell = tote_counts["ground"] > 0
            if target_counts_fn is not None:
                target_counts = target_counts_fn(mujoco_env=sonic_env.mujoco)
                agent.hud_lines = [
                    f"{target_counts['shelf']} TOTE AZUL NA ESTANTE",
                    f"{target_counts['table']} TOTE AZUL NA MESA",
                ]

            # Tasks with a per-episode command the operator must follow (e.g. the
            # mirror-table task: which hand, which side) provide their own HUD
            # lines; this overrides the generic tote-count HUD above. No-op for
            # tasks without it.
            hud_fn = getattr(task, "teleop_hud_lines", None)
            if hud_fn is not None:
                agent.hud_lines = hud_fn(mujoco_env=sonic_env.mujoco)

            if agent.reset_requested or tote_fell:
                # Discard any in-progress recording
                if exporter is not None and rec_state == RecordingState.RECORDING:
                    reason = "tote fell on the ground" if tote_fell else "reset requested"
                    print(f"[Record] Discarding in-progress episode ({reason})")
                    exporter.skip_and_start_new_episode()
                    # Close progress bar for discarded episode
                    if step_pbar is not None:
                        step_pbar.close()
                        step_pbar = None

                observation, privileged_info = env.reset()
                # synced_proprio = info.copy()  # capture sim state after reset for recording
                _on_episode_reset()
                obj_names = list(sonic_env.mujoco.mj_objects.keys())
                sim_cnt = 0
                # stabilized_printed = False
                rec_state = RecordingState.WAITING_FOR_LANDING
                initial_target_z = None
                if unity_bridge is not None:
                    # A reset can compile a new scene; take the re-export here
                    # rather than mid-episode.
                    unity_bridge.resync()
                print("[TeleopDecoupled] Environment reset complete")

            with telemetry.timer("update_viewer"):
                if not headless:
                    sonic_env.update_viewer()

            with telemetry.timer("update_reward"):
                sonic_env.update_reward()

            with telemetry.timer("update_render"):
                agent.update_render_caches(observation)

            if unity_bridge is not None:
                with telemetry.timer("unity_publish"):
                    # Throttles itself to --unity-publish-hz, so calling every
                    # step costs a clock read when it is not due.
                    unity_bridge.tick()

            """ # --- Print once when robot first stabilizes ---
            if robot.stabilized and not stabilized_printed:
                stabilized_printed = True
                obs = robot.prepare_obs()
                print("=" * 60)
                print("[Stabilized] Robot pose (vel converged)", datetime.now().strftime("%-H:%M:%S"), sim_cnt)
                print("-" * 60)
                print(f"  base_pose (qpos[:7]): {obs['floating_base_pose']}")
                print(f"  max |qvel[0:6]|:      {np.max(np.abs(robot.mjData.qvel[0:6])):.4f}")
                print("=" * 60) """

            with telemetry.timer("recode_data"):
                # --- Recording logic (runs at 50Hz) ---
                if exporter is not None:
                    if rec_state == RecordingState.WAITING_FOR_LANDING:
                        # Check if robot has landed (elastic band done) AND
                        # teleop policy is active (operator has re-aligned and
                        # pressed the activation button)
                        elastic_done = (
                            not agent._dropping
                            and (robot.elastic_band is None or not robot.elastic_band.enable)
                        )
                        teleop_active = agent._teleop_policy.is_active
                        if elastic_done and teleop_active and robot.stabilized and agent._cached_target_q is not None:
                            rec_state = RecordingState.RECORDING
                            initial_target_z = None
                            sim_cnt = 0  # Reset sim counter for new episode
                            # Create progress bar for this recording episode
                            step_pbar = tqdm(desc=f"Recording episode {episodes_saved + 1}", unit="frame",
                                            leave=False, position=1, bar_format="{desc} {n_fmt} {rate_fmt}")
                            print("[Record] Teleop active, starting episode recording")

                    if rec_state == RecordingState.RECORDING:
                        frame = _build_frame(agent, obj_names_schema, **data_frame)
                        # Keep the recorded prompt in sync with the CURRENT episode.
                        # Tasks whose instruction varies per episode (e.g. the
                        # industrial sorting task's quantity DR) would otherwise be
                        # saved under the prompt baked in at exporter init.
                        # NOTE: set the exporter's fallback instead of putting
                        # "task" in the frame — add_frame runs lerobot's
                        # validate_frame first, which rejects any key that isn't a
                        # declared feature ("Extra features: {'task'}").
                        exporter.task = task.instruction
                        exporter.add_frame(frame)
                        if step_pbar is not None:
                            step_pbar.update(1)

                        # Track initial target height
                        if initial_target_z is None and "target" in privileged_info:
                            initial_target_z = privileged_info["target"][2]

                        # Check episode end condition: target lifted >= 10cm
                        # if initial_target_z is not None and "target" in privileged_info:
                        #     current_z = privileged_info["target"][2]
                        #     if current_z - initial_target_z >= LIFT_THRESHOLD:
                        #         rec_state = RecordingState.EPISODE_DONE

                        if terminated or truncated :
                            rec_state = RecordingState.EPISODE_DONE

                    if rec_state == RecordingState.EPISODE_DONE:
                        # Close progress bar for this episode
                        if step_pbar is not None:
                            step_pbar.close()
                            step_pbar = None

                        ep_idx = exporter.episode_buffer["episode_index"]
                        exporter.save_episode()
                        _save_episode_env_config(exporter, task, ep_idx)
                        episodes_saved += 1
                        agent.episodes_saved = episodes_saved
                        print(
                            f"[Record] Episode {episodes_saved} saved "
                            f"(target lifted {LIFT_THRESHOLD}m)"
                        )
                        if episodes_saved >= num_episodes:
                            print(f"[Record] Reached {num_episodes} episodes, stopping")
                            break
                        # Auto-reset for next episode
                        observation, privileged_info = env.reset()
                        _on_episode_reset()
                        obj_names = list(sonic_env.mujoco.mj_objects.keys())
                        sim_cnt = 0
                        # stabilized_printed = False
                        rec_state = RecordingState.WAITING_FOR_LANDING
                        initial_target_z = None
                        if unity_bridge is not None:
                            unity_bridge.resync()
                        continue  # skip sleep / increment for this iteration

            elapsed = time.monotonic() - step_start
            sleep_time = control_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                # Only show timing when loop is slow and verbose_timing is disabled
                telemetry.log_timing_info(context=f"{sim_cnt: >3}: Control loop overran by {-sleep_time:.3f} seconds", threshold=0.001)
                # ...

            sim_cnt += 1
    except KeyboardInterrupt:
        print("Simulator interrupted by user.")
        # Close progress bar if active
        if step_pbar is not None:
            step_pbar.close()
        if exporter is not None and rec_state == RecordingState.RECORDING:
            print("[Record] Saving in-progress episode before exit...")
            try:
                ep_idx = exporter.episode_buffer["episode_index"]
                exporter.save_episode()
                _save_episode_env_config(exporter, task, ep_idx)
                episodes_saved += 1
                agent.episodes_saved = episodes_saved
                print(f"[Record] Episode {episodes_saved} saved (interrupted)")
            except Exception as e:
                print(f"[Record] Failed to save interrupted episode: {e}")
    finally:
        # Ensure progress bar is closed
        if step_pbar is not None:
            step_pbar.close()
        if unity_bridge is not None:
            print(f"[Unity] {unity_bridge.stats()}")
            unity_bridge.close()
        if exporter is not None:
            exporter.stop_video_writers()
            _finalize_session_metadata(run_save_dir, episodes_saved)
            print(f"[Record] Done. {episodes_saved} episodes saved to {run_save_dir}")
        env.close()
        agent.close()


def typer_main():
    typer.run(main)


if __name__ == "__main__":
    typer.run(main)


# python src/simple/cli/teleop_decoupled_wbc.py simple/G1WholebodyLocomotionPickBetweenTablesTeleop-v0 --target=graspnet1b:0 --sim-mode=mujoco --record --no-headless
