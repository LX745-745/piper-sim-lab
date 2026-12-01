"""Shared PiPER arm, RGB observations, contact, and demonstrated control."""
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

if os.name != 'nt':
    os.environ.setdefault('MUJOCO_GL', 'egl')
HERE = Path(__file__).resolve().parent

import cv2
import mujoco as mj
import numpy as np
import piper_ik


DEFAULT_ROBOT = HERE.parent / 'vendor' / 'agx_arm_sim' / 'mujoco' / 'agilex_arm' / 'agilex_piper'
ROBOT = Path(os.environ.get('PIPER_ROBOT_DIR', DEFAULT_ROBOT)).expanduser().resolve()
FRAME_DT = .05
JOINTS = [f'joint{i}' for i in range(1, 7)]
HOME = np.array([-.02, 1.55, -1.15, 0., .95, 0.])


def base_scene(name):
    if not (ROBOT / 'piper.xml').is_file():
        raise FileNotFoundError('Set PIPER_ROBOT_DIR to the PiPER MuJoCo model directory with piper.xml and assets')
    root = ET.parse(ROBOT / 'piper.xml').getroot()
    root.set('model', name)
    root.find('compiler').set('meshdir', str(ROBOT / 'assets'))
    root.find('option').set('timestep', '.002')
    world = root.find('worldbody')
    roll = world.find('.//body[@name="link6"]')
    ET.SubElement(roll, 'camera', name='wrist', pos='.08 0 -.035', xyaxes='0 1 0 .966 0 .259')
    ET.SubElement(world, 'geom', name='bench', type='box', pos='.23 0 -.021', size='.39 .32 .02', rgba='.56 .57 .58 1')
    ET.SubElement(world, 'light', name='bench_light', pos='.18 -.4 .8', diffuse='.70 .70 .70', dir='.12 .3 -1')
    ET.SubElement(world, 'light', name='fill_light', pos='.40 .25 .6', diffuse='.3 .3 .3', dir='-.11 -.4 -1', castshadow='false')
    return root, world


def add_mesh(root, name):
    ET.SubElement(root.find('asset'), 'mesh', name=name, file=str(HERE / 'assets' / (name + '.obj')))


class Arm:
    ACTION_SIZE = 7
    IMAGE_SHAPE = (256, 256, 3)
    VIDEO_SIZE = (672, 288)

    def __init__(self, root, render):
        self.model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        self.data = mj.MjData(self.model)
        self.render = mj.Renderer(self.model, 288, 384) if render else None
        self.wrist = self.model.camera('wrist').id
        self.overview = mj.MjvCamera()
        self.overview.lookat[:] = [.25, -.09, .105]
        self.overview.distance, self.overview.azimuth, self.overview.elevation = .66, 138, -24
        self.visual = mj.MjvOption()
        self.visual.geomgroup[3] = 0
        self.arm = [self.model.joint(name).id for name in JOINTS]
        self.qadr = self.model.jnt_qposadr[self.arm]
        self.limits = self.model.jnt_range[self.arm].T
        self.grip = self.model.joint('joint7').qposadr[0]
        self.link6 = self.model.body('link6').id
        self.fingers = {self.model.body(name).id for name in ('link7', 'link8')}
        self.bench = self.model.geom('bench').id

    def reset_arm(self):
        mj.mj_resetData(self.model, self.data)
        self.steps = 0
        self.data.qpos[self.qadr] = HOME
        self.data.ctrl[:] = [*HOME, .035]

    def free_pose(self, name, position, yaw=0.):
        index = self.model.joint(name).qposadr[0]
        self.data.qpos[index:index + 7] = [*position, math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]

    def settle(self):
        for _ in range(180):
            mj.mj_step(self.model, self.data)

    def holding(self, body):
        touching = set()
        for contact in self.data.contact:
            pair = {int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2])}
            if body in pair:
                touching.update(pair & self.fingers)
        return touching == self.fingers

    def touching(self, geom1, geom2):
        return any({con.geom1, con.geom2} == {geom1, geom2} for con in self.data.contact)

    def state(self):
        return np.asarray([*self.data.qpos[self.qadr], self.data.qpos[self.grip]], dtype=np.float32)

    def image(self):
        self.render.update_scene(self.data, camera=self.wrist, scene_option=self.visual)
        return cv2.resize(self.render.render(), (256, 256), interpolation=cv2.INTER_AREA)

    def picture(self):
        wrist = cv2.resize(self.image(), (288, 288))
        self.render.update_scene(self.data, camera=self.overview, scene_option=self.visual)
        return np.concatenate((self.render.render(), wrist), axis=1)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Expected seven finite controls')
        arm = np.clip(action[:6], *self.limits)
        arm = self.data.ctrl[:6] + np.clip(arm - self.data.ctrl[:6], -.15, .15)
        self.data.ctrl[:] = np.asarray([*arm, np.clip(action[6], 0., .035)], dtype=np.float32)
        self.steps += 1
        for _ in range(round(FRAME_DT / self.model.opt.timestep)):
            mj.mj_step(self.model, self.data)
            self.physics()
        self.measure()

    def close(self):
        if self.render is not None:
            self.render.close()


class Demonstrator:
    def __init__(self, sim, record):
        self.sim, self.record = sim, record
        self.frames, self.stages = [], []
        self.ik = piper_ik
        self.q = self.ik.SEED.copy()
        self.q[-1] = 2.65

    def pose(self, position, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        r = np.array([[c, s, 0], [s, -c, 0], [0, 0, -1]])
        model, data, link, joints = getattr(self.sim, 'ik_context',
                                           (self.sim.model, self.sim.data, self.sim.link6, self.sim.qadr))
        q, pos, ang = self.ik.solve_ik(model, data, link, joints,
                                       position, r, self.q, iters=500, lam=.025, w_pos=12., w_rot=1.6)
        if pos > .004 or ang > .055:
            raise ValueError(f'IK error {pos*1000:.1f} mm / {ang:.3f} rad at {np.round(position, 4)}')
        self.q = q
        return q

    def move(self, position, yaw, grip, steps, phase):
        self.move_joints(np.array([*self.pose(position, yaw), grip]), steps, phase)

    def move_joints(self, target, steps, phase):
        start = self.sim.data.ctrl.copy()
        for i in range(1, steps + 1):
            command = start + (i / steps) * (target - start)
            if self.record:
                image, state = self.sim.image(), self.sim.state()
            self.sim.step(command)
            if self.record:
                self.frames.append((image, state, self.sim.data.ctrl.astype(np.float32), phase))
        self.stages.append({'phase': phase, 'step': self.sim.steps, 'tool_xyz_m': self.sim.data.xpos[self.sim.link6].tolist(),
                            'grip_m': float(self.sim.data.qpos[self.sim.grip]), **self.sim.metrics()})


def video_frame(writer, sim, label):
    image = cv2.cvtColor(sim.picture(), cv2.COLOR_RGB2BGR)
    cv2.rectangle(image, (0, 0), (image.shape[1] - 1, 25), (22, 24, 26), -1)
    message = f'{label}   |   {sim.steps * FRAME_DT:.2f} s   |   {sim.caption()}'
    cv2.putText(image, message, (9, 18), cv2.FONT_HERSHEY_SIMPLEX, .46, (236, 240, 242), 1, cv2.LINE_AA)
    writer.write(image)
