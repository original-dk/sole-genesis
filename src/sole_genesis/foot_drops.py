import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from .affordance import label_inputs
from .rotations import axis_angle_to_mat, mat_to_quat, mv3, quat_to_mat
from .sim_genesis import PHYSICS_DT, configure_drives, make_scene
from .terrain import grid_xy, rotate_xy

SOLE_CENTER = (0.035, 0.0, -0.035)
SOLE_HALF_SIZE = (0.11, 0.044, 0.013)
ANKLE_HEIGHT = 0.017558
ANKLE_LIMIT_LOW = (-0.87267, -0.2618)
ANKLE_LIMIT_HIGH = (0.5236, 0.2618)
ANKLE_ARMATURE = 2 * 0.003609725

DROP_MJCF = f"""<mujoco model="g1_ankle_drop">
    <compiler angle="radian"/>
    <worldbody>
      <body name="load">
        <freejoint/>
        <inertial pos="0 0 0.09" mass="35" diaginertia="0.35 0.35 0.25"/>
        <body name="ankle_pitch">
          <joint name="pitch" axis="0 1 0" range="{ANKLE_LIMIT_LOW[0]} {ANKLE_LIMIT_HIGH[0]}"/>
          <inertial pos="-0.007269 0 0.011137" mass="0.074" diaginertia="1.89e-5 1.41e-5 6.92e-6"/>
          <body name="sole" pos="0 0 {-ANKLE_HEIGHT}">
            <joint name="roll" axis="1 0 0" range="{ANKLE_LIMIT_LOW[1]} {ANKLE_LIMIT_HIGH[1]}"/>
            <inertial pos="0.026505 0 -0.016425" mass="0.608" diaginertia="0.00167 0.00162 0.00022"/>
            <geom type="box" pos="{" ".join(map(str, SOLE_CENTER))}"
                  size="{" ".join(map(str, SOLE_HALF_SIZE))}" friction="1 0.005 0.0001"/>
          </body>
        </body>
      </body>
    </worldbody>
</mujoco>"""


class FootDrops:
    def __init__(self, terrain, num_envs):
        self.terrain = terrain
        self.num_envs = num_envs
        self.device = terrain.device
        self.gs, self.scene = make_scene(self.device)
        self.ground = terrain.add_to_scene(self.scene, self.gs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drop.xml"
            path.write_text(DROP_MJCF, encoding="utf-8")
            self.robot = self.scene.add_entity(
                self.gs.morphs.MJCF(file=str(path), visualization=False, align=False)
            )
            self.scene.build(n_envs=num_envs)
        self.sole = self.robot.get_link("sole")
        self.load = self.robot.get_link("load")
        self.ankle_dofs = [self.robot.get_joint(name).dofs_idx_local[0] for name in ("pitch", "roll")]
        armature = self.tensor((ANKLE_ARMATURE, ANKLE_ARMATURE))
        configure_drives(
            self.robot,
            self.ankle_dofs,
            armature * (20 * math.pi) ** 2,
            armature * (80 * math.pi),
            self.tensor((50.0, 50.0)),
            armature,
        )
        self.robot.control_dofs_position(torch.zeros(num_envs, 2, device=self.device), self.ankle_dofs)
        self.load_inertia = self.robot.get_links_inertia([self.load.idx_local]).clone()
        width, depth = SOLE_HALF_SIZE[:2]
        xy = grid_xy((7, 5), 1.0, (0.0, 0.0), self.device).reshape(-1, 2)
        xy = xy * self.tensor((width / 3, depth / 2)) - self.tensor((width, depth))
        self.support_points = torch.cat((xy, torch.zeros_like(xy[:, :1])), -1)

    def tensor(self, values):
        return torch.tensor(values, device=self.device)

    def uniform(self, low, high, *shape):
        return low + (high - low) * torch.rand((self.num_envs, *shape), device=self.device)

    def sole_pose(self):
        rotation = quat_to_mat(self.sole.get_quat())
        offset = self.tensor((SOLE_CENTER[0], SOLE_CENTER[1], SOLE_CENTER[2] - SOLE_HALF_SIZE[2]))
        return self.sole.get_pos() + mv3(rotation, offset), rotation

    @torch.no_grad()
    def sample(self):
        terrain, n = self.terrain, self.num_envs
        tile = terrain.origins[torch.randint(len(terrain.origins), (n,), device=self.device)]
        xy = tile + torch.stack((self.uniform(1.05, 7.5), self.uniform(0.55, 4.45)), -1)
        yaw = self.uniform(-math.pi, math.pi)
        stance_offset = self.uniform(0.25, 0.40)[:, None] * self.tensor((1.0, 0.0))
        stance_height = terrain.heights(xy - rotate_xy(stance_offset, yaw))
        roll, pitch = self.uniform(-0.15, 0.15, 2).unbind(-1)
        touchdown = torch.stack(
            (self.uniform(-0.2, 0.5), self.uniform(-0.2, 0.2), self.uniform(-0.6, -0.05), roll, pitch), -1
        )
        yaw_rot = axis_angle_to_mat(self.tensor((0.0, 0.0, 1.0)), yaw)
        sole_rot = (
            yaw_rot
            @ axis_angle_to_mat(self.tensor((0.0, 1.0, 0.0)), pitch)
            @ axis_angle_to_mat(self.tensor((1.0, 0.0, 0.0)), roll)
        )
        # Clear the terrain beneath the tilted sole, including treads at the edge of a gap.
        corners = self.tensor(((-1, -1), (-1, 1), (1, -1), (1, 1))) * self.tensor(SOLE_HALF_SIZE[:2])
        offsets = mv3(sole_rot[:, None], torch.cat((corners, corners[:, :1] * 0), -1))
        release_z = (terrain.heights(xy[:, None] + offsets[..., :2]) - offsets[..., 2]).amax(-1)
        release_z = torch.maximum(release_z, terrain.heights(xy)) + 0.015
        sole_pos = torch.cat((xy, release_z[:, None]), -1)
        sole_offset = mv3(sole_rot, self.tensor((SOLE_CENTER[0], 0.0, SOLE_CENTER[2] - SOLE_HALF_SIZE[2])))
        ankle_offset = mv3(
            yaw_rot,
            mv3(
                axis_angle_to_mat(self.tensor((0.0, 1.0, 0.0)), pitch), self.tensor((0.0, 0.0, -ANKLE_HEIGHT))
            ),
        )
        qpos = torch.cat(
            (sole_pos - sole_offset - ankle_offset, mat_to_quat(yaw_rot), torch.stack((pitch, roll), -1)), -1
        )
        self.robot.set_qpos(qpos)
        velocity = torch.zeros(n, 8, device=self.device)
        velocity[:, :3] = mv3(sole_rot, touchdown[:, :3])
        self.robot.set_dofs_velocity(velocity)
        mass = self.uniform(17.5, 52.5)
        self.robot.set_links_mass(mass[:, None], [self.load.idx_local])
        self.robot.set_links_inertia(
            self.load_inertia * (mass / 35)[:, None, None, None], [self.load.idx_local]
        )
        self.robot.set_friction_ratio(self.uniform(0.3, 1.2)[:, None], [self.sole.idx_local])
        push_yaw = self.uniform(-math.pi, math.pi)
        push = torch.stack((push_yaw.cos(), push_yaw.sin(), torch.zeros_like(push_yaw)), -1)
        push *= (self.uniform(0, 0.3) * mass * 9.81)[:, None]
        touched = torch.zeros(n, dtype=torch.bool, device=self.device)
        first_xy = xy.clone()
        up = self.tensor((0.0, 0.0, 1.0))
        for _ in range(round(0.6 / PHYSICS_DT)):
            load_up = quat_to_mat(self.load.get_quat())[..., :, 2]
            torque = 400 * torch.linalg.cross(load_up, up.expand_as(load_up))
            tilt_velocity = self.load.get_ang() * self.tensor((1.0, 1.0, 0.0))
            torque -= 12 * tilt_velocity
            torque *= 200 / torque.norm(dim=-1, keepdim=True).clamp_min(200)
            self.robot.apply_links_external_wrench(
                force=(touched[:, None] * push)[:, None],
                torque=torque[:, None],
                links_idx_local=[self.load.idx_local],
                ref=self.gs.link_ref_frame.link_COM,
            )
            self.scene.step()
            contact = self.robot.get_links_net_contact_force()[:, self.sole.idx_local, 2] > 1
            current_xy = self.sole_pose()[0][:, :2]
            first_xy = torch.where((contact & ~touched)[:, None], current_xy, first_xy)
            touched |= contact

        final_pos, sole_rot = self.sole_pose()
        ankle = self.robot.get_dofs_position(self.ankle_dofs)
        roll = torch.atan2(sole_rot[:, 2, 1], sole_rot[:, 2, 2])
        pitch = torch.asin(-sole_rot[:, 2, 0].clamp(-1, 1))
        contacts = self.robot.get_contacts(with_entity=self.ground, is_padded=True)
        sole_samples = final_pos[:, None] + mv3(sole_rot[:, None], self.support_points)
        nearby = (sole_samples[..., 2] - terrain.heights(sole_samples[..., :2])).abs() < 0.007
        nearby &= touched[:, None]
        valid = torch.cat((contacts["valid_mask"], nearby), -1)
        world_xy = torch.cat((contacts["position"][..., :2], sole_samples[..., :2]), 1)
        points = torch.where(valid[..., None], world_xy, 0.0)
        center = points.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        offsets = (points - center[:, None]) * valid[..., None]
        covariance = offsets.transpose(1, 2) @ offsets
        # The determinant/trace ratio estimates the squared spread perpendicular to a contact line.
        support = torch.linalg.det(covariance) / covariance.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-8)
        tipping = (
            (roll.abs() > math.radians(15))
            | (pitch.abs() > math.radians(25))
            | (quat_to_mat(self.load.get_quat())[:, 2, 2] < math.cos(math.radians(10)))
            | ((ankle - self.tensor(ANKLE_LIMIT_LOW)).amin(-1) < 0.005)
            | ((self.tensor(ANKLE_LIMIT_HIGH) - ankle).amin(-1) < 0.005)
            | (support < 0.004**2)
        )
        falling = ~touched | (final_pos[:, 2] < stance_height - 0.25)
        slipping = (final_pos[:, :2] - first_xy).norm(dim=-1) > 0.04
        outcome = torch.where(falling, 1, torch.where(tipping, 2, torch.where(slipping, 3, 0)))
        inputs = label_inputs(terrain, xy, yaw, stance_height, touchdown)
        return torch.cat((inputs, outcome[:, None], xy, yaw[:, None], stance_height[:, None]), -1)


def collect_drops(args, terrain):
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    data = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(args.samples, 38))
    sim = FootDrops(terrain, min(args.envs, args.samples))
    totals = np.zeros(4, dtype=int)
    for start in range(0, args.samples, sim.num_envs):
        rows = sim.sample()[: args.samples - start].cpu().numpy()
        data[start : start + len(rows)] = rows
        totals += np.bincount(rows[:, 33].astype(int), minlength=4)
        if start == 0 or (start // sim.num_envs + 1) % 100 == 0:
            print(f"drops={start + len(rows)} outcomes={totals.tolist()}", flush=True)
    data.flush()
    del data
    temporary.replace(output)
    print(f"drops={args.samples} hold/fall/tip/slip={totals.tolist()} file={output}", flush=True)
