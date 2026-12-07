import math
import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from .foot_drops import SOLE_CENTER, SOLE_HALF_SIZE
from .rotations import axis_angle_to_mat, mat_to_quat, mv3, quat_to_mat
from .sim_genesis import DECIMATION, configure_drives, make_scene

NOMINAL_BASE_HEIGHT = 0.76
NUM_JOINTS = 29
MOTOR_SMALL = (25, 0.003609725)
MOTORS = {
    "hip_pitch": (88, 0.01017752),
    "hip_roll": (139, 0.025101925),
    "hip_yaw": (88, 0.01017752),
    "knee": (139, 0.025101925),
    "ankle_pitch": (50, 0.00721945),
    "ankle_roll": (50, 0.00721945),
    "waist_yaw": (88, 0.01017752),
    "waist_roll": (50, 0.00721945),
    "waist_pitch": (50, 0.00721945),
    "shoulder_pitch": MOTOR_SMALL,
    "shoulder_roll": MOTOR_SMALL,
    "shoulder_yaw": MOTOR_SMALL,
    "elbow": MOTOR_SMALL,
    "wrist_roll": MOTOR_SMALL,
    "wrist_pitch": (5, 0.00425),
    "wrist_yaw": (5, 0.00425),
}
DEFAULT_JOINT_POS = {
    r".*_hip_pitch_joint": -0.312,
    r".*_knee_joint": 0.669,
    r".*_ankle_pitch_joint": -0.363,
    r".*_elbow_joint": 0.6,
    r".*_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
}


def numbers(element, name, default):
    return [float(value) for value in element.get(name, default).split()]


class G1:
    def __init__(self, path, device):
        path = Path(path).resolve()
        self.xml = ET.parse(path)
        root = self.xml.getroot()
        world = root.find("worldbody")
        pelvis = world.find("body[@name='pelvis']")
        if pelvis is None:
            raise ValueError(f"{path}: expected the G1 MJCF with floating pelvis")
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.SubElement(root, "compiler")
        compiler.set(
            "meshdir", str((path.parent / compiler.get("meshdir", ".")).resolve()).replace("\\", "/")
        )
        joints = pelvis.findall(".//joint")
        self.joint_names = tuple(joint.attrib["name"] for joint in joints)
        if len(self.joint_names) != NUM_JOINTS:
            raise ValueError(f"{path}: expected {NUM_JOINTS} joints, found {len(self.joint_names)}")
        self.tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
        efforts, armature = zip(
            *(MOTORS[re.sub(r"^(left_|right_)|_joint$", "", name)] for name in self.joint_names), strict=True
        )
        self.effort_limit, self.armature = self.tensor(efforts), self.tensor(armature)
        self.kp = self.armature * (20 * math.pi) ** 2
        self.kd = self.armature * (80 * math.pi)
        self.action_scale = 0.25 * self.effort_limit / self.kp
        self.joint_limits = self.tensor([numbers(joint, "range", "-3.14 3.14") for joint in joints])
        self.default_joint_pos = self.tensor(
            [
                next(
                    (value for pattern, value in DEFAULT_JOINT_POS.items() if re.fullmatch(pattern, name)),
                    0.0,
                )
                for name in self.joint_names
            ]
        )
        self.legs = []
        self.foot_names = []
        for side in ("left", "right"):
            names = tuple(
                f"{side}_{joint}_link"
                for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
            )
            self.foot_names.append(names[-1])
            body = pelvis
            chain = []
            for name in names:
                body = body.find(f"body[@name='{name}']")
                joint = body.find("joint")
                chain.append(
                    (
                        self.joint_names.index(joint.attrib["name"]),
                        self.tensor(numbers(body, "pos", "0 0 0")),
                        quat_to_mat(self.tensor(numbers(body, "quat", "1 0 0 0"))),
                        self.tensor(numbers(joint, "axis", "0 0 1")),
                    )
                )
            self.legs.append(chain)
            for geom in body.findall("geom"):
                if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0":
                    body.remove(geom)
            ET.SubElement(
                body,
                "geom",
                type="box",
                pos=" ".join(map(str, SOLE_CENTER)),
                size=" ".join(map(str, SOLE_HALF_SIZE)),
                friction="1 0.005 0.0001",
            )
        self.sole_offset = self.tensor((SOLE_CENTER[0], SOLE_CENTER[1], SOLE_CENTER[2] - SOLE_HALF_SIZE[2]))
        self.sole_corners = self.tensor(((0, 0, 0), (-1, -1, 0), (-1, 1, 0), (1, -1, 0), (1, 1, 0)))
        self.sole_corners *= self.tensor(SOLE_HALF_SIZE)

    def kinematics(self, state):
        """Sole centers, sole headings, five points per sole, and knee/shin samples."""
        base_pos_w, base_rot_mat_w, _, _, joint_pos, _ = state
        feet, rotations, knee_shin = [], [], []
        for chain in self.legs:
            pos, rot = base_pos_w, base_rot_mat_w
            for index, (joint_index, offset, fixed_rot, axis) in enumerate(chain):
                pos = pos + mv3(rot, offset)
                rot = rot @ fixed_rot @ axis_angle_to_mat(axis, joint_pos[..., joint_index])
                if index == 3:
                    knee = pos
                elif index == 4:
                    knee_shin.extend((knee, (knee + pos) * 0.5))
            feet.append(pos + mv3(rot, self.sole_offset))
            rotations.append(rot)
        foot_pos = torch.stack(feet, -2)
        foot_rot = torch.stack(rotations, -3)
        sole_points = foot_pos[..., None, :] + mv3(foot_rot[..., None, :, :], self.sole_corners)
        return foot_pos, foot_rot, sole_points, torch.stack(knee_shin, -2)


class G1Sim:
    def __init__(self, robot, terrain, num_envs):
        self.robot_description = robot
        self.terrain = terrain
        self.device = terrain.device
        self.gs, self.scene = make_scene(self.device, batch_dofs=True)
        self.ground = terrain.add_to_scene(self.scene, self.gs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "g1.xml"
            robot.xml.write(path, encoding="utf-8")
            self.robot = self.scene.add_entity(
                self.gs.morphs.MJCF(file=str(path), visualization=False, align=False)
            )
            self.scene.build(n_envs=num_envs)
        self.num_envs = num_envs
        joints = [self.robot.get_joint(name) for name in robot.joint_names]
        self.joint_dof_indices = [joint.dofs_idx_local[0] for joint in joints]
        self.joint_qpos_indices = [joint.qs_idx_local[0] for joint in joints]
        self.foot_indices = [self.robot.get_link(name).idx_local for name in robot.foot_names]
        torso_name = next(link.name for link in self.robot.links if link.name.startswith("torso_link"))
        self.torso = self.robot.get_link(torso_name).idx_local
        self.torso_mass = self.robot.get_links_mass([self.torso]).clone()
        self.torso_com = self.robot.get_links_COM([self.torso]).clone()
        self.torso_inertia = self.robot.get_links_inertia([self.torso]).clone()
        self.default_qpos = self.robot.get_qpos().clone()
        configure_drives(
            self.robot, self.joint_dof_indices, robot.kp, robot.kd, robot.effort_limit, robot.armature
        )

    def state(self):
        return (
            self.robot.get_pos().clone(),
            quat_to_mat(self.robot.get_quat()),
            self.robot.get_vel().clone(),
            self.robot.get_ang().clone(),
            self.robot.get_dofs_position(self.joint_dof_indices).clone(),
            self.robot.get_dofs_velocity(self.joint_dof_indices).clone(),
        )

    def reset(self, env_indices, state):
        base_pos_w, base_rot_mat_w, base_lin_vel_w, base_ang_vel_w, joint_pos, joint_vel = state
        qpos = self.default_qpos[env_indices].clone()
        qpos[:, :7] = torch.cat((base_pos_w, mat_to_quat(base_rot_mat_w)), -1)
        qpos[:, self.joint_qpos_indices] = joint_pos
        self.robot.set_qpos(qpos, envs_idx=env_indices)
        base_ang_vel = mv3(base_rot_mat_w.transpose(-1, -2), base_ang_vel_w)
        self.robot.set_dofs_velocity(
            torch.cat((base_lin_vel_w, base_ang_vel), -1), list(range(6)), envs_idx=env_indices
        )
        self.robot.set_dofs_velocity(joint_vel, self.joint_dof_indices, envs_idx=env_indices)

    def randomize(self, env_indices, parameters):
        robot, indices = self.robot_description, self.joint_dof_indices
        kp, kd, mass, com_x, com_y, com_z, friction, _ = parameters.unbind(-1)
        self.robot.set_dofs_kp(kp[:, None] * robot.kp, indices, envs_idx=env_indices)
        self.robot.set_dofs_kv(kd[:, None] * robot.kd, indices, envs_idx=env_indices)
        nominal_mass = self.torso_mass[env_indices]
        new_mass = nominal_mass + mass[:, None]
        self.robot.set_links_mass(new_mass, [self.torso], envs_idx=env_indices)
        inertia = self.torso_inertia[env_indices] * (new_mass / nominal_mass)[..., None, None]
        self.robot.set_links_inertia(inertia, [self.torso], envs_idx=env_indices)
        com = self.torso_com[env_indices] + torch.stack((com_x, com_y, com_z), -1)[:, None]
        self.robot.set_links_COM(com, [self.torso], envs_idx=env_indices)
        self.robot.set_friction_ratio(friction[:, None].expand(-1, self.robot.n_links), envs_idx=env_indices)

    def step(self, target_joint_pos, previous_target, delay_steps, push):
        for substep in range(DECIMATION):
            target = torch.where((delay_steps > substep)[:, None], previous_target, target_joint_pos)
            self.robot.control_dofs_position(target, self.joint_dof_indices)
            self.robot.apply_links_external_wrench(
                force=push[:, None], links_idx_local=[self.torso], ref=self.gs.link_ref_frame.link_COM
            )
            self.scene.step()
        return self.state(), self.robot.get_links_net_contact_force()[:, self.foot_indices, 2] > 4
