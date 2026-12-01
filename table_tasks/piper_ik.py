"""MuJoCo inverse kinematics used by the table demonstrations."""
import mujoco
import numpy as np


ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]


def rot_error(R_cur, R_tgt):
    e = np.zeros(3)
    for i in range(3):
        e += np.cross(R_cur[:, i], R_tgt[:, i])
    return 0.5 * e


def solve_ik(model, data, bid, qadrs, target_pos, target_R, seed,
             iters=400, lam=0.08, w_pos=4.0, w_rot=1.0):
    """阻尼最小二乘 IK。

    注意：求解过程会直接改写 data.qpos（相当于瞬移机械臂），
    结束后必须把仿真状态还原，否则手里的方块会被丢在原地。
    """
    qpos_save = data.qpos.copy()
    qvel_save = data.qvel.copy()

    for adr, v in zip(qadrs, seed):
        data.qpos[adr] = v
    mujoco.mj_forward(model, data)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
    lo = np.array([model.jnt_range[j][0] for j in jids])
    hi = np.array([model.jnt_range[j][1] for j in jids])

    for _ in range(iters):
        mujoco.mj_forward(model, data)
        R_cur = data.xmat[bid].reshape(3, 3)
        err = np.concatenate([(target_pos - data.xpos[bid]) * w_pos,
                              rot_error(R_cur, target_R) * w_rot])
        if np.linalg.norm(err) < 1e-4:
            break
        mujoco.mj_jac(model, data, jacp, jacr, data.xpos[bid], bid)
        J = np.vstack([jacp * w_pos, jacr * w_rot])[:, qadrs]
        dq = np.clip(J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), err), -0.12, 0.12)
        cur = np.clip(np.array([data.qpos[a] for a in qadrs]) + dq, lo, hi)
        for adr, v in zip(qadrs, cur):
            data.qpos[adr] = v

    mujoco.mj_forward(model, data)
    q_out = np.array([data.qpos[a] for a in qadrs])
    err_pos = np.linalg.norm(target_pos - data.xpos[bid])
    err_rot = np.linalg.norm(rot_error(data.xmat[bid].reshape(3, 3), target_R))

    # 还原仿真状态
    data.qpos[:] = qpos_save
    data.qvel[:] = qvel_save
    mujoco.mj_forward(model, data)
    return q_out, err_pos, err_rot


def solve_ik_multi(model, data, bid, qadrs, target_pos, target_R, seed,
                   iters=400, lam=0.08, w_pos=4.0, w_rot=1.0):
    """多初值 IK：对 joint1 取多个偏置分别求解，取残差最小的。

    单一初值在 y>0 区域容易收敛到局部极小（姿态误差大），
    而姿态误差 0.2 rad 就会让指尖偏离 28mm，直接抓空。
    """
    best = (1e9, None, None, None)
    base = np.array(seed, dtype=float)
    for d1 in (-0.7, -0.35, 0.0, 0.35, 0.7):
        sd = base.copy()
        sd[0] = base[0] + d1
        q, ep, er = solve_ik(model, data, bid, qadrs, target_pos, target_R, sd,
                             iters=iters, lam=lam, w_pos=w_pos, w_rot=w_rot)
        score = ep * 1000 + er * 100.0          # 位置(mm) 与姿态(rad) 加权
        if score < best[0]:
            best = (score, q, ep, er)
    return best[1], best[2], best[3]
