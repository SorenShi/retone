"""Frozen CuboiLeo SuperMimic policy; inputs match its paper-observation checkpoint.

Upstream: CuboiLeo/SuperMimic-Reproduced, ba610534 (MIT, Yuxi Liu).
Only measured joints, pelvis IMU, past actions and reference commands are inputs.
"""
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import socket

TERMS = (29, 29, 3, 3, 29)


class BatchedClient:
    """Stateless inference client for the local CUDA batch server."""
    def __init__(self, path):
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(120)
        self.connection.connect(path)

    def __call__(self, obs, goal):
        if obs.shape != (1,930) or goal.shape != (1,680):
            raise ValueError('Expected one 930/680-dimensional observation/goal pair')
        self.connection.sendall(np.concatenate([obs[0],goal[0]]).astype('<f4').tobytes())
        data = bytearray()
        while len(data) < 29*4:
            chunk = self.connection.recv(29*4-len(data))
            if not chunk: raise ConnectionError('SuperMimic inference server disconnected')
            data.extend(chunk)
        return np.frombuffer(data,dtype='<f4').reshape(1,29).copy()


def inverse_rotate(q, v):
    xyz = q[..., 1:]
    t = 2 * np.cross(xyz, v)
    return v - q[..., :1] * t + np.cross(xyz, t)


def goal_features(qpos, qvel, default):
    q = qpos[:, 3:7]
    grav = inverse_rotate(q, np.broadcast_to([0., 0., -1.], (len(q), 3)))
    yaw = np.arctan2(2*(q[:, 0]*q[:, 3]+q[:, 1]*q[:, 2]), 1-2*(q[:, 2]**2+q[:, 3]**2))
    yaw_q = np.zeros_like(q)
    yaw_q[:, 0], yaw_q[:, 3] = np.cos(yaw/2), np.sin(yaw/2)
    lin = inverse_rotate(yaw_q, qvel[:, :3])
    return np.concatenate([qpos[:, 7:]-default, qvel[:, 6:], grav, qvel[:, 3:6], lin, qpos[:, 2:3]], axis=1).astype(np.float32)


class Policy:
    def __init__(self, path=None, device='cpu'):
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device(device)
        path = Path(path or os.environ['TONE_SUPERMIMIC_POLICY'])
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['config']['env'].get('anchor_obs', False):
            raise ValueError('This adapter requires the proprioception-only checkpoint')
        self.state = {k: v.to(self.device) for k, v in checkpoint['policy'].items()}
        self.layers = {}
        for prefix in ('encoders.motion.mlp.net', 'decoder.mlp.net'):
            self.layers[prefix] = sorted(int(k.split('.')[-2]) for k in self.state
                                         if k.startswith(prefix+'.') and k.endswith('.weight'))
        assert self.state['encoders.motion.scale'].shape == (680,)
        assert self.state['decoder.scale'].shape == (930,)

    def mlp(self, x, prefix):
        layers = self.layers[prefix]
        for i in layers:
            x = F.linear(x, self.state[f'{prefix}.{i}.weight'], self.state[f'{prefix}.{i}.bias'])
            if i != layers[-1]:
                x = F.silu(x)
        return x

    @torch.inference_mode()
    def __call__(self, obs, goal):
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        goal = torch.as_tensor(goal, dtype=torch.float32, device=self.device)
        latent = torch.tanh(self.mlp(goal*self.state['encoders.motion.scale'], 'encoders.motion.mlp.net'))
        action = self.mlp(torch.cat([latent, obs*self.state['decoder.scale']], -1), 'decoder.mlp.net')
        return action.cpu().numpy()


class History:
    def __init__(self, default):
        self.default = np.asarray(default)
        self.frames = None
        self.action = np.zeros(29)

    def observation(self, q, qd, gyro, quat):
        frame = np.concatenate([q-self.default, qd, gyro, inverse_rotate(quat, np.array([0.,0.,-1.])), self.action])
        self.frames = (np.repeat(frame[None], 10, axis=0) if self.frames is None
                       else np.concatenate([self.frames[1:], frame[None]]))
        return np.concatenate([part.reshape(-1) for part in np.split(self.frames, np.cumsum(TERMS)[:-1], axis=1)]).astype(np.float32)
