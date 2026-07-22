import os
import imageio
import numpy as np

# 注意：isaacgym必须在torch之前
import isaacgym
from isaacgym import gymapi

import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *
from legged_gym.utils import (
    get_args,
    export_policy_as_jit,
    task_registry
)


def play(args):

    # =============================
    # 环境配置
    # =============================

    env_cfg, train_cfg = task_registry.get_cfgs(
        name=args.task
    )

    # 只保留一个机器人录制
    env_cfg.env.num_envs = 1

    # terrain
    env_cfg.terrain.num_rows = 1
    env_cfg.terrain.num_cols = 1
    env_cfg.terrain.curriculum = False

    # 关闭随机
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.randomize_friction = False
    env_cfg.domain_rand.push_robots = False

    env_cfg.env.test = True



    # =============================
    # 创建环境
    # =============================

    env, _ = task_registry.make_env(
        name=args.task,
        args=args,
        env_cfg=env_cfg
    )


    obs = env.get_observations()



    # =============================
    # 加载模型
    # =============================

    train_cfg.runner.resume = True


    ppo_runner, train_cfg = task_registry.make_alg_runner(
        env=env,
        name=args.task,
        args=args,
        train_cfg=train_cfg
    )


    policy = ppo_runner.get_inference_policy(
        device=env.device
    )


    print("==============================")
    print("Policy loaded")
    print("==============================")


    # 检查robot

    body_num = env.gym.get_actor_rigid_body_count(
        env.envs[0],
        0
    )

    print("Robot body number:", body_num)

    print("Initial DOF:")
    print(env.dof_pos[0])



    # =============================
    # 创建camera
    # =============================

    camera_props = gymapi.CameraProperties()

    camera_props.width = 1280
    camera_props.height = 720
    camera_props.horizontal_fov = 90
    camera_props.enable_tensors = False

    camera_handle = env.gym.create_camera_sensor(
        env.envs[0],
        camera_props
    )


        # 初始camera位置
        # 后面循环会更新，实现跟随

    # base_handle = env.gym.find_actor_rigid_body_handle(
    #     env.envs[0],
    #     env.actor_handles[0],
    #     "base"
    # )

    # local_transform = gymapi.Transform()

    # # 相机安装在机器人头部前方
    # local_transform.p = gymapi.Vec3(
    #     -2.5,
    #     0.0,
    #     1.2
    # )

    # # 稍微向下看一点
    # local_transform.r = gymapi.Quat.from_axis_angle(
    #     gymapi.Vec3(0,1,0),
    #     np.deg2rad(10)
    # )

    # env.gym.attach_camera_to_body(
    #     camera_handle,
    #     env.envs[0],
    #     base_handle,
    #     local_transform,
    #     gymapi.FOLLOW_TRANSFORM
    # )

    # =============================
    # 视频
    # =============================
    video_path = "go2_play1.mp4"

    writer = imageio.get_writer(
        video_path,
        fps=30,
        codec="libx264",
        quality=8
    )

    print("Start recording")

    # 每2步保存一帧（可根据需要调整）
    record_interval = 2

    # =============================
    # rollout
    # =============================

    for i in range(3000):


        with torch.no_grad():

            actions = policy(
                obs.detach()
            )


        # 第一次打印
        if i == 0:

            print("==============================")
            print("Command:")
            print(env.commands[0])

            print("Action:")
            print(actions[0])

            print("==============================")



        obs, _, rewards, dones, infos = env.step(
            actions.detach()
        )

        env.gym.fetch_results(
            env.sim,
            True
        )
        # 获取机器人世界坐标
        root_pos = env.root_states[0, 0:3].cpu().numpy()

        # 相机放在机器人左前上方（世界坐标）
        cam_pos = gymapi.Vec3(
            root_pos[0] + 2.8,
            root_pos[1] - 2.0,
            root_pos[2] + 1.4
        )

        # 一直看向机器人身体
        cam_target = gymapi.Vec3(
            root_pos[0],
            root_pos[1],
            root_pos[2] + 0.25
        )

        env.gym.set_camera_location(
            camera_handle,
            env.envs[0],
            cam_pos,
            cam_target
        )
        # =============================
        # render camera
        # =============================
        env.gym.step_graphics(env.sim)
        env.gym.render_all_camera_sensors(env.sim)


        img = env.gym.get_camera_image(
            env.sim,
            env.envs[0],
            camera_handle,
            gymapi.IMAGE_COLOR
        )


        img = img.reshape(
            camera_props.height,
            camera_props.width,
            4
        )


        img = np.ascontiguousarray(
            img[:, :, :3]
        )

        if i % record_interval == 0:
            writer.append_data(img)





    writer.close()


    print("==============================")
    print("Video saved:")
    print(video_path)
    print("==============================")



    import gc
    gc.collect()



if __name__ == "__main__":

    args = get_args()

    play(args)