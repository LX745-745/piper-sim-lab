"""Two identical PiPERs cooperate on a single deformable T-shirt."""
from copy import deepcopy
import math
import xml.etree.ElementTree as ET

from fold_soft_scene import CENTER, HEIGHT, PINCH, SIDES, FlexibleShirt, frame
from manip import FRAME_DT, HOME, JOINTS, ROBOT, base_scene, cv2, mj, np

TASK = 'use two PiPER arms together to lift and fold the flexible T-shirt inward'
COLLECTION_WORKERS = 4
COLLECTION_SPLITS = {'train': (100, 6), 'validation': (1000, 3), 'test': (2000, 4)}
BASES = np.array([[0., -.242, 0.], [0., .038, .036]])
PREFIXES = ('', 'second_')
LOCAL_YAW = math.radians(95.)
OPEN = .035


def duplicate_arm(root, world):
    first = world.find('body[@name="base_link"]')
    first.set('pos', ' '.join(map(str, BASES[0])))
    base = deepcopy(first)
    base.set('pos', ' '.join(map(str, BASES[1])))
    copies = [(world, base)]
    for section in ('contact', 'equality', 'actuator'):
        parent = root.find(section)
        copies.extend((parent, deepcopy(element)) for element in parent)
    for parent, clone in copies:
        for element in clone.iter():
            for attribute in ('name', 'body1', 'body2', 'joint', 'joint1', 'joint2'):
                if attribute in element.attrib:
                    element.set(attribute, PREFIXES[1] + element.get(attribute))
        parent.append(clone)
    root.remove(root.find('keyframe'))


class TaskSim(FlexibleShirt):
    ACTION_SIZE = 14
    IMAGE_SHAPE = (256, 512, 3)
    VIDEO_SIZE = (960, 288)

    def __init__(self, render=True):
        root, world = base_scene('Two PiPERs folding one flexible shirt')
        root.find('option').attrib.update(iterations='10', timestep='.003125', jacobian='sparse')
        world.find('.//body[@name="link6"]/camera').set('fovy', '75')
        duplicate_arm(root, world)
        ET.SubElement(world, 'geom', name='arm_b_mount', type='box', pos='0 .038 .0175',
                      size='.057 .057 .0185', rgba='.22 .24 .25 1')
        self.add_shirt(root, world, ('link6', 'second_link6'))
        super().__init__(root, render)
        self.bind_shirt()
        self.joints = np.array([[self.model.joint(prefix + name).id for name in JOINTS] for prefix in PREFIXES])
        self.joint_positions = self.model.jnt_qposadr[self.joints]
        self.joint_limits = self.model.jnt_range[self.joints]
        self.grippers = np.array([self.model.joint(prefix + 'joint7').qposadr[0] for prefix in PREFIXES])
        self.tools = [self.model.body(prefix + 'link6').id for prefix in PREFIXES]
        self.cameras = [self.model.camera(prefix + 'wrist').id for prefix in PREFIXES]
        self.kine = mj.MjModel.from_xml_path(str(ROBOT / 'piper.xml'))
        self.kine_data = mj.MjData(self.kine)
        self.kine_tool = self.kine.body('link6').id
        self.kine_joints = self.kine.jnt_qposadr[[self.kine.joint(name).id for name in JOINTS]]
        self.geom_owner = np.zeros(self.model.ngeom + 1, dtype=np.uint8)
        for side, prefix in enumerate(PREFIXES):
            bodies = [self.model.body(prefix + name).id for name in ['base_link', *(f'link{i}' for i in range(1, 9))]]
            self.geom_owner[np.flatnonzero(np.isin(self.model.geom_bodyid, bodies))] = side + 1
        self.overview.lookat[:] = [*CENTER, .165]
        self.overview.distance, self.overview.azimuth, self.overview.elevation = 1.02, 102, -35

    def reset_arm(self):
        mj.mj_resetData(self.model, self.data)
        self.steps = 0
        self.data.qpos[self.joint_positions] = HOME
        self.data.ctrl.reshape(2, 7)[:] = [*HOME, OPEN]
        self.held = [[], []]
        self.grasp_steps = [None, None]
        self.grasp_counts = [0, 0]
        self.shared_lift_steps = 0
        self.interarm_contacts = 0
        self.minimum_wrist_gap = float('inf')

    def state(self):
        return self.data.qpos[np.column_stack((self.joint_positions, self.grippers)).ravel()].astype(np.float32)

    def image(self):
        views = []
        for camera in self.cameras:
            self.render.update_scene(self.data, camera=camera, scene_option=self.visual)
            views.append(cv2.resize(self.render.render(), (256, 256), interpolation=cv2.INTER_AREA))
        return np.concatenate(views, axis=1)

    def picture(self):
        views = [cv2.resize(rgb, (288, 288)) for rgb in np.hsplit(self.image(), 2)]
        self.render.update_scene(self.data, camera=self.overview, scene_option=self.visual)
        panels = [self.render.render(), *views]
        for panel, title in zip(panels, ('SCENE', 'PIPER A / WRIST', 'PIPER B / WRIST'), strict=True):
            cv2.putText(panel, title, (9, 275), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
        return np.concatenate(panels, axis=1)

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError('Expected fourteen finite dual-arm controls')
        target = action.reshape(2, 7)
        ctrl = self.data.ctrl.reshape(2, 7)
        joints = np.clip(target[:, :6], self.joint_limits[:, :, 0], self.joint_limits[:, :, 1])
        ctrl[:, :6] += np.clip(joints - ctrl[:, :6], -.15, .15)
        ctrl[:, 6] = np.clip(target[:, 6], 0., OPEN)
        ctrl[:] = ctrl.astype(np.float32)
        self.steps += 1
        collision = False
        for _ in range(round(FRAME_DT / self.model.opt.timestep)):
            mj.mj_step(self.model, self.data)
            self.physics()
            if not collision:
                pairs = self.geom_owner[self.data.contact.geom]
                collision = bool(np.any((pairs[:, 0] * pairs[:, 1] == 2) & (self.data.contact.dist < 0.)))
        self.interarm_contacts += collision
        self.measure()

    def physics(self):
        for side, (tool, grip, command) in enumerate(zip(self.tools, self.grippers, self.data.ctrl[6::7], strict=True)):
            if self.held[side]:
                if command > .026:
                    self.released[side] = self.steps
                    self.release(self.held[side])
            elif self.grasp_counts[side] < side + 1 and command < .008 and self.data.qpos[grip] < .024:
                self.held[side] = self.try_grasp(tool, side)
                if self.held[side]:
                    self.grasped[side] = True
                    self.grasp_counts[side] += 1
                    if self.grasp_steps[side] is None:
                        self.grasp_steps[side] = self.steps

    def measure(self):
        if all(self.held) and min(np.max(self.cloth[nodes, 2]) for nodes in self.held) > HEIGHT + .017:
            self.shared_lift_steps += 1
        wrists = self.data.xpos[self.tools]
        self.minimum_wrist_gap = min(self.minimum_wrist_gap, float(np.linalg.norm(wrists[0] - wrists[1])))
        good = (self.interarm_contacts == 0 and self.shared_lift_steps >= 8 and self.grasp_counts == [1, 2]
                and all(step is not None for step in self.released) and np.all(self.data.qpos[self.grippers] > .025)
                and np.all(wrists[:, 2] > .190))
        if good:
            hems, width, drift = self.shape()
            good = (hems[0] > -.026 and hems[1] < .026 and width < .091 and drift < .026
                    and float(np.quantile(self.cloth[:, 2], .90)) < HEIGHT + .021)
        self.stable = self.stable + 1 if good else 0

    def metrics(self):
        return {**super().metrics(), 'left_grasp_step': self.grasp_steps[0], 'right_grasp_step': self.grasp_steps[1],
                'grasp_counts': self.grasp_counts.copy(), 'shared_lift_steps': self.shared_lift_steps,
                'interarm_contact_steps': self.interarm_contacts,
                'minimum_wrist_gap_m': self.minimum_wrist_gap if self.steps else None,
                'wrist_xyz_m': self.data.xpos[self.tools].tolist(), 'grippers_m': self.data.qpos[self.grippers].tolist()}

    def caption(self):
        status = ''.join(letter if held else '-' for letter, held in zip('AB', self.held, strict=True))
        return f'{super().caption()} / holding {status} / shared lift {self.shared_lift_steps * FRAME_DT:.2f} s'

    def demonstrate(self, teacher, negative=False):
        poses = np.zeros((2, 3))
        initial = teacher.q.copy()
        initial[-1] = 0.
        seeds = [initial, initial.copy()]

        def move(targets, grips, steps, phase):
            nonlocal poses
            commands = []
            for side, (target, grip) in enumerate(zip(targets, grips, strict=True)):
                local = target - BASES[side]
                q, pos_error, angle_error = teacher.ik.solve_ik(
                    self.kine, self.kine_data, self.kine_tool, self.kine_joints,
                    local, frame(LOCAL_YAW), seeds[side], iters=500, lam=.025, w_pos=12., w_rot=1.6)
                if pos_error > .004 or angle_error > .055:
                    raise ValueError(f'Arm {side} IK error in {phase}: {pos_error*1000:.1f} mm, {angle_error:.3f} rad')
                seeds[side] = q
                commands.extend([*q, grip])
            poses = np.asarray(targets).copy()
            teacher.move_joints(np.array(commands), steps, phase)

        def move_one(side, target, grips, steps, phase):
            targets = poses.copy()
            targets[side] = target
            move(targets, grips, steps, phase)

        def choose_point(side):
            nodes = self.shoulders[side]
            target = self.xy + [[.035, -.050], [.005, .051]][side]
            nearest = np.argmin(np.linalg.norm(self.cloth[nodes, :2] - target, axis=1))
            return self.cloth[nodes[nearest]].copy()

        def captured_point(side):
            if self.held[side]:
                vertex = self.held[side][0]
                offsets[side] = -(frame(LOCAL_YAW) @ self.model.eq_data[self.constraints[vertex], :3])
                pick[side] = self.cloth[vertex]

        pick = np.array([choose_point(side) for side in range(2)])
        offsets = np.tile(-(frame(LOCAL_YAW) @ PINCH), (2, 1))
        above = (pick + offsets).copy()
        above[:, 2] = .222
        close = [0., OPEN if negative else 0.]
        move(above, [OPEN, OPEN], 26, 'BOTH_APPROACH')
        move(pick + offsets, [OPEN, OPEN], 17, 'BOTH_ALIGN')
        move(pick + offsets, close, 22, 'BOTH_GRIP')
        if not self.held[0] or (not negative and not self.held[1]):
            raise ValueError(f'Required cloth edge missed, captured {[bool(hold) for hold in self.held]}')
        for side in range(2):
            captured_point(side)
        move(pick + offsets + [[0., .006, .029], [0., -.006, .029]], close, 23, 'BOTH_LIFT')
        move(poses, close, 13, 'BOTH_HOLD_FOR_ALIGNMENT')
        set_down = pick[1] + offsets[1] + [0., -.003, .003]
        move_one(1, set_down, close, 16, 'B_LOWER_WHILE_A_HOLDS')
        move_one(1, set_down, [close[0], OPEN], 25, 'B_RELEASE_WHILE_A_HOLDS')
        move_one(1, [*set_down[:2], .224], [close[0], OPEN], 16, 'B_LIFT_CLEAR')
        move_one(1, [.197, .058, .235], [close[0], OPEN], 24, 'B_PARK')
        for side, sign in enumerate(SIDES):
            label = 'A_FOLD_B_CLEAR' if side == 0 else 'B_FOLD_A_CLEAR'
            grips = [close[0], OPEN] if side == 0 else [OPEN, close[1]]
            if side == 1:
                pick[side] = choose_point(side)
                offsets[side] = -(frame(LOCAL_YAW) @ PINCH)
                move_one(side, [*pick[side, :2], .221], [OPEN, OPEN], 23, 'B_REAPPROACH')
                move_one(side, pick[side] + offsets[side], [OPEN, OPEN], 15, 'B_REALIGN')
                move_one(side, pick[side] + offsets[side], grips, 21, 'B_REGRIP')
                if not negative and not self.held[side]:
                    raise ValueError('B missed the second grip on the cloth edge')
                captured_point(side)
            crease = self.xy[1] + sign * (.014 if side == 0 else .022)
            reach = abs(pick[side, 1] - crease)
            for waypoint, angle in enumerate(np.deg2rad([43, 69, 96, 123, 149, 167])):
                arc = np.array([pick[side, 0], crease + sign * reach * np.cos(angle),
                                HEIGHT + .005 + .86 * reach * np.sin(angle)])
                move_one(side, arc + offsets[side], grips, 18 if side == 1 and waypoint == 0 else 8, label)
            final = np.array([pick[side, 0], crease - sign * reach * .91, HEIGHT + .027]) + offsets[side]
            move_one(side, final, grips, 11, f'ARM_{side+1}_PLACE')
            grips[side] = OPEN
            move_one(side, final, grips, 25, f'ARM_{side+1}_RELEASE')
            move_one(side, [*final[:2], .218 if side == 0 else .222], grips, 17, f'ARM_{side+1}_CLEAR_FINGERS')
            retreat = np.array([.186, -.219, .243]) if side == 0 else np.array([final[0] + .029, final[1] - .008, .246])
            move_one(side, retreat, grips, 29, f'ARM_{side+1}_RETREAT')
        move(poses, [OPEN, OPEN], 48, 'SETTLE')
