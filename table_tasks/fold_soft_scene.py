"""Fold a continuous elastic T-shirt surface using temporary grasps on textile vertices."""
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
from manip import Arm, HERE, JOINTS, ROBOT, base_scene, mj

TASK = 'fold both sides of the fully flexible T-shirt inward and release it'
COLLECTION_WORKERS = 4
COLLECTION_SPLITS = {'train': (100, 12), 'validation': (1000, 4), 'test': (2000, 6)}
CENTER = np.array([.279, -.102])
HEIGHT = .028
RADIUS = .0017
SIDES = (-1, 1)
YAWS = tuple(map(math.radians, (12., 72.)))
PINCH = np.array([0., 0., .141])


def frame(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]])


class FlexibleShirt(Arm):
    def add_shirt(self, root, world, tool_names):
        surface = json.loads((HERE / 'assets' / 'shirt_flex.json').read_text())
        self.initial = np.array(surface['xy'], dtype=float)
        points = np.column_stack((self.initial, np.zeros(len(self.initial))))
        # The flat board and the arm are separate from the cloth. All textile vertices move.
        ET.SubElement(world, 'geom', name='folding_surface', type='box', pos=f'.279 -.102 {HEIGHT-.013}',
                      size='.107 .104 .013', rgba='.30 .34 .36 1', friction='1.3 .006 .001')
        cloth = ET.SubElement(world, 'flexcomp', name='shirt', type='direct', dim='2',
                              pos=f'{CENTER[0]} {CENTER[1]} {HEIGHT+.005}', radius=str(RADIUS), mass='.052',
                              rgba='.75 .13 .47 1', point=' '.join(f'{x:.8f}' for x in points.ravel()),
                              element=' '.join(str(i) for tri in surface['triangles'] for i in tri))
        ET.SubElement(cloth, 'contact', selfcollide='auto', friction='1.25 .008 .001',
                      solref='.009 1', solimp='.92 .99 .0005')
        ET.SubElement(cloth, 'edge', equality='true', solref='.010 1', solimp='.95 .99 .002', damping='.004')
        self.shoulders = [np.flatnonzero((sign * self.initial[:, 1] > .039) & (self.initial[:, 0] > -.016))
                          for sign in SIDES]
        self.torso = np.flatnonzero((np.abs(self.initial[:, 1]) < .018) & (self.initial[:, 0] < .018))
        equality = root.find('equality')
        for tool, shoulder in zip(tool_names, self.shoulders, strict=True):
            for index in shoulder:
                ET.SubElement(equality, 'connect', name=f'pinch_{index}', body1=tool, body2=f'shirt_{index}',
                              anchor='0 0 0', active='false', solref='.007 1', solimp='.965 .995 .001')

    def bind_shirt(self):
        self.nodes = [self.model.body(f'shirt_{i}').id for i in range(len(self.initial))]
        self.flex_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, 'shirt')
        offset = self.model.flex_vertadr[self.flex_id]
        self.vertices = slice(offset, offset + len(self.nodes))
        if (self.model.nflex != 1 or set(self.model.flex_vertbodyid[self.vertices]) != set(self.nodes)
                or np.any(self.model.body_jntnum[self.nodes] != 3) or np.any(self.model.body_geomnum[self.nodes])):
            raise ValueError('The shirt must be one flexible surface with three free axes per vertex')
        self.constraints = {i: self.model.equality(f'pinch_{i}').id for i in np.concatenate(self.shoulders)}

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.xy = CENTER + rng.uniform(-.004, .004, 2)
        self.model.flex_rgba[self.flex_id, :3] = [.75, .13, .47] + rng.uniform(-.016, .016, 3)
        self.reset_arm()
        drift = self.xy - CENTER
        translation = self.model.body_jntadr[self.nodes]
        for j in range(2):
            self.data.qpos[self.model.jnt_qposadr[translation + j]] += drift[j]
        self.active = []
        self.grasped = [False, False]
        self.released = [None, None]
        self.active_side = None
        self.stable = 0
        self.settle()
        self.settled = self.cloth.copy()
        self.initial_width = self.shape()[1]

    @property
    def cloth(self):
        return self.data.flexvert_xpos[self.vertices]

    def try_grasp(self, tool, side):
        rotation = self.data.xmat[tool].reshape(3, 3)
        center = self.data.xpos[tool]
        candidates = self.shoulders[side]
        local = (self.cloth[candidates] - center) @ rotation
        jaw = local - PINCH
        close = (np.abs(jaw[:, 0]) < .016) & (np.abs(jaw[:, 1]) < .014) & (np.abs(jaw[:, 2]) < .008)
        indices = candidates[close][np.argsort(np.linalg.norm(jaw[close], axis=1))[:3]]
        for index in indices:
            constraint = self.constraints[index]
            self.model.eq_data[constraint, :3] = rotation.T @ (self.cloth[index] - center)
            self.model.eq_data[constraint, 3:6] = (0., 0., 0.)
            self.data.eq_active[constraint] = True
        return list(indices)

    def release(self, indices):
        self.data.eq_active[[self.constraints[i] for i in indices]] = False
        indices.clear()

    def shape(self):
        torso = np.median(self.cloth[self.torso, :2], axis=0)
        hems = [float(np.median(self.cloth[s, 1] - torso[1])) for s in self.shoulders]
        width = float(np.quantile(self.cloth[:, 1], .97) - np.quantile(self.cloth[:, 1], .03))
        return hems, width, float(np.linalg.norm(torso - np.median(self.settled[self.torso, :2], axis=0)))

    def metrics(self):
        (left, right), width, drift = self.shape()
        return {'left_grasped': self.grasped[0], 'right_grasped': self.grasped[1],
                'left_release_step': self.released[0], 'right_release_step': self.released[1],
                'left_edge_offset_m': left, 'right_edge_offset_m': right, 'initial_width_m': self.initial_width,
                'width_m': width, 'torso_drift_m': drift, 'cloth_p90_m': float(np.quantile(self.cloth[:, 2], .90)),
                'cloth_top_m': float(self.cloth[:, 2].max()), 'stable_steps': self.stable, 'success': self.stable >= 8}

    def caption(self):
        hems, width, _ = self.shape()
        return f'cloth width {1000*width:.0f} mm / left {1000*hems[0]:.0f} right {1000*hems[1]:.0f} mm'


class TaskSim(FlexibleShirt):
    def __init__(self, render=True):
        root, world = base_scene('PiPER flexible shirt folding')
        root.find('option').attrib.update(iterations='10', timestep='.003125', jacobian='sparse')
        world.find('.//body[@name="link6"]/camera').set('fovy', '75')
        self.add_shirt(root, world, ('link6', 'link6'))
        super().__init__(root, render)
        self.bind_shirt()
        kine = mj.MjModel.from_xml_path(str(ROBOT / 'piper.xml'))
        self.ik_context = (kine, mj.MjData(kine), kine.body('link6').id,
                           kine.jnt_qposadr[[kine.joint(name).id for name in JOINTS]])
        self.overview.lookat[:] = [.277, -.096, .105]
        self.overview.distance, self.overview.azimuth, self.overview.elevation = .61, 137, -36

    def physics(self):
        if self.active:
            if self.data.ctrl[6] > .026:
                self.released[self.active_side] = self.steps
                self.release(self.active)
                self.active_side = None
            return
        if self.data.ctrl[6] >= .008 or self.data.qpos[self.grip] >= .024:
            return
        for side in SIDES:
            index = int(side == 1)
            if not self.grasped[index] and (index == 0 or self.released[0]):
                self.active = self.try_grasp(self.link6, index)
                if self.active:
                    self.active_side = index
                    self.grasped[index] = True
                    break

    def measure(self):
        hems, width, drift = self.shape()
        good = (all(step is not None for step in self.released) and self.data.qpos[self.grip] > .025
                and self.data.xpos[self.link6, 2] > .172 and hems[0] > -.026 and hems[1] < .026
                and width < .091 and drift < .024
                and float(np.quantile(self.cloth[:, 2], .90)) < HEIGHT + .021)
        self.stable = self.stable + 1 if good else 0

    def demonstrate(self, teacher, negative=False):
        for side, (sign, yaw) in enumerate(zip(SIDES, YAWS, strict=True)):
            def move(xyz, grip, steps, phase):
                teacher.move(xyz, yaw, grip, steps, ('LEFT' if side == 0 else 'RIGHT') + '_' + phase)

            nodes = self.shoulders[side]
            target = self.xy + [.020, sign * .050]
            selected = nodes[np.argmin(np.linalg.norm(self.cloth[nodes, :2] - target, axis=1))]
            pick = self.cloth[selected].copy()
            offset = -(frame(yaw) @ PINCH)
            move([*pick[:2], .209], .035, 27, 'APPROACH')
            move(pick + offset, .035, 18, 'ALIGN')
            close = .035 if negative else 0.
            move(pick + offset, close, 23, 'GRIP')
            if not negative and self.active_side != side:
                raise ValueError(f'The cloth is outside the pinch region on side {side}')
            if not negative:
                first = self.active[0]
                offset = -(frame(yaw) @ self.model.eq_data[self.constraints[first], :3])
                pick = self.cloth[first].copy()
            hinge = self.xy[1] + sign * .016
            reach = max(.018, abs(pick[1] - hinge))
            for angle in np.linspace(0., math.radians(165.), 9)[1:]:
                target = [pick[0], hinge + sign * reach * np.cos(angle), pick[2] + .82 * reach * np.sin(angle)]
                move(np.array(target) + offset, close, 9, 'FOLD')
            final = np.array([pick[0], hinge - sign * reach * .91, HEIGHT + .007]) + offset
            move(final, close, 12, 'PLACE')
            move(final, .035, 15, 'RELEASE')
            move([*final[:2], .207], .035, 25, 'RETREAT')
        move([*final[:2], .207], .035, 70, 'HOLD')
