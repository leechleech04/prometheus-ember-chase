"""저장한 PPO 체크포인트에서 정책만 불러온다.

torch 2.16.0 + stable-baselines3 2.9.2 조합에서 PPO.load가 ZIP 스트림을 읽다 실패해서,
policy.pth를 메모리로 읽은 뒤 불러온다. 체크포인트 파일 자체는 정상이다.
"""
import io
import zipfile

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy


def load_policy(path):
    policy = ActorCriticPolicy(gym.spaces.Box(0.0, 1.0, (726,), np.float32),
                               gym.spaces.Discrete(5), lambda _: 0.0,
                               net_arch=dict(pi=[128, 128], vf=[128, 128]))
    with zipfile.ZipFile(path) as z:
        state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu",
                           weights_only=True)
    policy.load_state_dict(state)
    policy.set_training_mode(False)
    return policy
