"""自訂的特徵擷取網路：小地圖用 CNN（看圖的網路）處理，其他數值照舊。

觀察值（map 模式，184 個）＝ 前 32 個數值（進度、身體、鎚子、身體探測線）
                          ＋ 144 格小地圖（12×12，由上到下、由左到右）
                          ＋ 8 條鎚頭探測線
CNN 天生知道「哪一格在哪一格旁邊」，比把 144 格攤平成一串數字更容易看出邊緣、牆壁、平台。
"""

import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MapCNNExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, map_n=12, n_vec_front=32, n_vec_back=8, cnn_out=128):
        n_obs = observation_space.shape[0]
        assert n_obs == n_vec_front + map_n * map_n + n_vec_back, f"觀察值數量 {n_obs} 和小地圖設定對不上"
        n_vec = n_vec_front + n_vec_back
        super().__init__(observation_space, features_dim=cnn_out + n_vec)
        self.map_n, self.front, self.back = map_n, n_vec_front, n_vec_back
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(),      # 12×12
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # 6×6
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),     # 6×6
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, cnn_out), nn.ReLU(),
        )

    def forward(self, obs):
        front = obs[:, :self.front]
        grid = obs[:, self.front:self.front + self.map_n ** 2].reshape(-1, 1, self.map_n, self.map_n)
        back = obs[:, self.front + self.map_n ** 2:]
        return torch.cat([front, self.cnn(grid), back], dim=1)
