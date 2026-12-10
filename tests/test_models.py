import os
import sys
import unittest
import xml.etree.ElementTree as ET

import torch

from sole_genesis.actor import HISTORY_LENGTH, PROPRIO_DIM, Actor, map_blurs
from sole_genesis.affordance import binary_metrics, label_inputs, label_model
from sole_genesis.cli import DEFAULT_ROBOT
from sole_genesis.encoder import Encoder
from sole_genesis.robot import G1
from sole_genesis.sensors import TerrainSensors
from sole_genesis.terrain import MAP_SHAPE, Terrain
from sole_genesis.train_encoder import sequence_loss
from sole_genesis.world_model import WorldModel


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        cls.device = torch.device("cpu")

    def test_label_shapes_and_auc_ties(self):
        terrain = Terrain(("stairs_up",), (5,), 7, self.device)
        xy = torch.tensor([[2.0, 2.0], [3.0, 2.0]], requires_grad=True)
        inputs = label_inputs(terrain, xy, torch.zeros(2), torch.zeros(2), torch.zeros(5))
        self.assertEqual(inputs.shape, (2, 33))
        label_model()(inputs).sum().backward()
        self.assertTrue(torch.isfinite(xy.grad).all())
        self.assertAlmostEqual(
            binary_metrics(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 1.0]))["auroc"], 0.5
        )

    def test_encoder_to_actor_transition_is_differentiable(self):
        encoder = Encoder(8)
        actor = Actor(compact=True)
        memory = torch.zeros(2, 8, *MAP_SHAPE)
        scan = torch.rand(2, 40, *MAP_SHAPE)
        memory, _, height, uncertainty, features = encoder(scan, memory, torch.zeros(2))
        maps = encoder.policy_map(height, uncertainty, features).detach()
        history = torch.zeros(2, HISTORY_LENGTH, PROPRIO_DIM)
        actions, points = actor(history, torch.zeros(2, 3), maps, map_blurs(maps), torch.ones(2) * 0.1)
        self.assertEqual(actions.shape, (2, 29))
        self.assertEqual(points.shape, (2, 8, 2))
        actions.sum().backward()
        self.assertTrue(torch.isfinite(actor.query_head[-1].weight.grad).all())
        self.assertGreater(float(actor.query_head[-1].bias.grad.abs().sum()), 0)

    def test_world_model_keeps_local_state_and_gradients(self):
        robot = G1(DEFAULT_ROBOT, self.device)
        terrain = Terrain(("gaps",), (5,), 7, self.device)
        model = WorldModel(robot, terrain, hidden_dims=(32,))
        position = torch.tensor([[2.0, 2.5, 0.76], [3.0, 2.5, 0.76]])
        velocity = torch.zeros(2, 3)
        joint_pos = robot.default_joint_pos[None].expand(2, -1)
        state = (
            position,
            torch.eye(3).expand(2, -1, -1),
            velocity,
            velocity,
            joint_pos,
            torch.zeros_like(joint_pos),
        )
        action = torch.zeros_like(joint_pos, requires_grad=True)
        params = torch.ones(2, 8)
        predicted = model.step(state, action, action, params, velocity)
        self.assertEqual(model.features(state).shape[-1], model.input_dim - 69)
        for actual, expected in zip(predicted, state, strict=True):
            torch.testing.assert_close(actual, expected)
        with torch.no_grad():
            model.network[-1].weight.normal_(std=0.01)
        updated = model.step(state, action, action, params, velocity)
        (updated[0].sum() + updated[4].sum()).backward()
        self.assertTrue(torch.isfinite(action.grad).all())
        self.assertGreater(float(action.grad.abs().sum()), 0)

    def test_bundled_g1_mesh_paths_match_case(self):
        root = ET.parse(DEFAULT_ROBOT).getroot()
        mesh_dir = DEFAULT_ROBOT.parent / root.find("compiler").get("meshdir", ".")
        files = {path.relative_to(mesh_dir).as_posix() for path in mesh_dir.rglob("*") if path.is_file()}
        for mesh in root.findall("./asset/mesh"):
            name = mesh.attrib["file"]
            with self.subTest(mesh=name):
                self.assertIn(name, files)

    def test_lidar_sweeps_keep_distinct_rays_late_in_training(self):
        terrain = Terrain(("flat",), (1,), 7, self.device)
        sensors = TerrainSensors(terrain, lidar_rays=64, depth_shape=(4, 3))
        pose = torch.zeros(1, 4)
        rays, _ = sensors.directions(pose, torch.tensor([1_000_000_000]))
        self.assertEqual(len(rays[0].unique(dim=0)), 64)

    def test_encoder_bf16_sequence_backpropagates_finite_gradients(self):
        terrain = Terrain(("gaps",), (5,), 7, self.device)
        sensors = TerrainSensors(terrain, lidar_rays=64, depth_shape=(8, 6))
        encoder = Encoder(8).to(memory_format=torch.channels_last)
        label = label_model().eval().requires_grad_(False)
        loss = sequence_loss(encoder, label, terrain, sensors, 2, 2, True, 16, bf16=True)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in encoder.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_fused_rays_match_torch_on_heightfield(self):
        if os.environ.get("TRITON_INTERPRET") == "1":
            device = self.device
        elif (
            sys.platform == "linux"
            and torch.cuda.is_available()
            and torch.version.cuda is not None
            and torch.cuda.get_device_capability()[0] >= 8
        ):
            device = torch.device("cuda")
        else:
            self.skipTest("Triton ray parity requires NVIDIA CUDA or the Triton interpreter")
        from sole_genesis.cuda_raycast import trace_heightfield

        terrain = Terrain(("gaps", "stairs_up"), (9,), 7, device)
        sensors = TerrainSensors(terrain, lidar_rays=23, depth_shape=(8, 6))
        x = torch.linspace(-0.2, 8.2, 23, device=device)
        y = torch.stack((torch.full_like(x, 2.5), torch.full_like(x, 7.5)))
        xy = torch.stack((x.expand_as(y), y), -1)
        z = terrain.heights(xy) + 1
        z[:, 1] -= 2  # A first hit before the second range sample.
        directions, _ = sensors.directions(xy, torch.tensor([137, 549], device=device))
        directions[:, 0, 2] = 0.1  # Ignore an upward ray, even when obstructed.
        directions[:, 1, 2] = -1
        origins = torch.cat((xy, z[..., None]), -1)
        ref_range, ref_hit = sensors.trace_torch(xy, z, directions[..., :2], directions[..., 2])
        ray_range, hit = trace_heightfield(
            origins, directions, terrain.height_map, sensors.distances, terrain.spacing
        )
        self.assertTrue(hit.any())
        self.assertTrue((~hit).any())
        torch.testing.assert_close(hit, ref_hit & (directions[..., 2] < -0.035))
        torch.testing.assert_close(ray_range[hit], ref_range[hit])

        pose = torch.tensor([[2.6, 2.4, 0.3, 0.0], [3.4, 7.8, -0.5, 0.1]], device=device)
        motion = torch.tensor([[0.08, 0.02, 0.1, 0.01], [0.09, -0.01, 0.03, -0.03]], device=device)
        phases = torch.tensor([137, 549], device=device)
        sensors.trace_cuda = None
        expected = [
            sensors.voxels(pose, motion, phases, moving=moving, noise=False) for moving in (False, True)
        ]
        sensors.trace_cuda = trace_heightfield
        for moving, reference in zip((False, True), expected, strict=True):
            with self.subTest(moving=moving):
                torch.testing.assert_close(
                    sensors.voxels(pose, motion, phases, moving=moving, noise=False), reference
                )


if __name__ == "__main__":
    unittest.main()
