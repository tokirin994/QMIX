import numpy as np

class EnvParams:
    """论文定义的系统参数与QMIX训练参数"""
    def __init__(self):
        # -------------------------- 卫星与小区参数（论文5.1） --------------------------
        self.N = 9  # 卫星数量（论文：9颗）
        self.M = 76  # 总小区数量（论文：76个）
        self.J = 15  # 单卫星覆盖小区数（论文：15个）
        self.K_max = 3  # 单卫星最大波束数（论文：3个）
        
        # -------------------------- 业务参数（论文表2） --------------------------
        self.rt_arrival_min = 20  # RT业务到达率下限（Mbps）
        self.rt_arrival_max = 100  # RT业务到达率上限（Mbps）
        self.nrt_arrival_min = 100  # NRT业务到达率下限（Mbps）
        self.nrt_arrival_max = 700  # NRT业务到达率上限（Mbps）
        self.T_ttl = 40  # RT业务生存时间（时隙数，论文：40）
        self.L_max = 50 * 1024 * 1024  # NRT队列最大长度（50Mbit）
        self.packet_size = 2000  # 数据包大小（bit，论文：2000bit）
        self.T_slot = 2e-3  # 时隙时长（s，论文：2ms）
        
        # -------------------------- 信道与天线参数（论文5.1） --------------------------
        self.sat_altitude = 1500e3  # 卫星高度（m，论文：1500km）
        self.bandwidth = 200e6  # 系统带宽（Hz，论文：200MHz）
        self.P_sat = 10 ** (13 / 10)  # 卫星总功率（13dBW转线性值）
        self.theta_3dB = 3 * np.pi / 180  # 3dB波束宽度（弧度，论文：3°）
        self.G_T_max = 10 ** (34.3 / 10)  # 发射天线最大增益（34.3dBi转线性值）
        self.G_R_max = 10 ** (33.8 / 10)  # 接收天线最大增益（33.8dBi转线性值）
        self.lambda_c = 3e8 / 28e9  # 载波波长（28GHz频段，论文参考Starlink）
        self.T_noise = 300  # 噪声温度（K，论文：300K）
        self.kappa = 1.38e-23  # 玻尔兹曼常数
        
        # -------------------------- QMIX训练参数（论文表2） --------------------------
        self.alpha = 0.7  # 效用函数权重（论文最优值）
        self.mu = 10  # 小区-卫星关联权重（论文最优值）
        self.gamma = 0.98  # 折扣因子（论文：0.98）
        self.lr = 1e-3  # 学习率（论文：1e-3）
        self.epsilon_start = 0.5  # 初始探索率
        self.epsilon_end = 0.01  # 最终探索率
        self.epsilon_decay = 7000  # 探索率衰减步数（匹配训练总episode）
        self.batch_size = 128  # 批大小（论文：128）
        self.replay_buffer_size = 3000  # 经验回放池大小（论文：3000episode）
        self.target_update_freq = 200  # 目标网络更新频率（论文：200episode）
        self.episodes = 7000  # 训练总episode（论文：7000）
        self.steps_per_episode = 128  # 每episode步数（论文：128）
        
        # -------------------------- 归一化常数（论文表2） --------------------------
        self.Delta_norm = 2000  # 负载差归一化常数（Mbps）
        self.Xi_norm = 76  # 多服务小区数归一化常数
        self.Gamma_norm = 270e6  # 吞吐量归一化常数（bit/时隙）
        self.Psi_norm = 40  # 延迟归一化常数（时隙）

# 实例化参数对象，供其他模块调用
params = EnvParams()