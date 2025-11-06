import numpy as np
import torch
from config.params import params

class SatelliteEnv:
    """卫星通信环境：生成MDP状态（论文4.1），实现环境步进"""
    def __init__(self, u_assoc, sat_coverage):
        self.params = params
        self.N = params.N  # 卫星数（智能体数）
        self.M = params.M  # 小区数
        self.J = params.J  # 单卫星覆盖小区数
        self.K_max = params.K_max  # 最大波束数
        self.u_assoc = u_assoc  # 小区-卫星关联矩阵（来自core/cell_sat_assoc.py）
        self.sat_coverage = sat_coverage  # 卫星覆盖矩阵
        self.spatial_patterns = self._init_spatial_patterns()  # 空间隔离波束模式（论文4.1.3）
    
    def _init_spatial_patterns(self):
        """预定义空间隔离波束模式：减少动作空间，避免星内干扰（论文4.1.3）"""
        # J=15个小区中选择K_max=3个不相邻小区，共10种模式
        return [
            [0, 5, 10], [1, 6, 11], [2, 7, 12], [3, 8, 13], [4, 9, 14],
            [0, 6, 12], [1, 7, 13], [2, 8, 14], [3, 9, 0], [4, 10, 1]
        ]
    
    def reset(self):
        """重置环境状态（每个episode开始时调用）"""
        params = self.params
        N, J, T_ttl = params.N, params.J, params.T_ttl
        max_packets_nrt = int(params.L_max / params.packet_size)
        
        # 1. RT队列：phi[n][j][l] = 卫星n的小区j中等待l时隙的RT数据包数
        self.phi = np.zeros((N, J, T_ttl), dtype=int)
        self.q = np.sum(self.phi, axis=2)  # RT队列总长度（数据包数）
        
        # 2. NRT队列：d[n][j] = 卫星n的小区j的NRT数据包数（不超过最大长度）
        self.d = np.random.randint(0, max_packets_nrt, size=(N, J))
        
        # 3. 信道增益：h[n][j] = 卫星n到小区j的信道增益（论文公式2+ITU-R模型）
        self.h = self._calculate_channel_gain()
        
        # 返回初始全局状态与局部观测
        initial_state = self._get_global_state()
        initial_obs = [self._get_local_observation(n) for n in range(N)]
        return initial_state, initial_obs
    
    def _calculate_channel_gain(self):
        """计算信道增益（论文公式2+ITU-R S.1528/S.465-6天线模型）"""
        params = self.params
        N, J = params.N, params.J
        h = np.zeros((N, J))
        
        for n in range(N):
            for j in range(J):
                # 1. 发射天线增益G_T（论文公式3，ITU-R S.1528）
                theta_T = np.random.uniform(0, 90)  # 发射天线离轴角（度）
                theta_b = params.theta_3dB / 2  # 3dB波束半宽（弧度转度）
                Y = 1.5 * theta_b
                L_s = -6.75  # 主瓣与近旁瓣交点增益（dB）
                L_F = 0  # 远旁瓣电平（dBi）
                Z = Y * 10 ** (0.04 * (10 * np.log10(params.G_T_max) + L_s - L_F))
                
                if theta_T <= theta_b:
                    G_T_dB = 10 * np.log10(params.G_T_max)
                elif theta_b < theta_T <= Y:
                    G_T_dB = 10 * np.log10(params.G_T_max) - 3 * (theta_T / theta_b) ** 2
                elif Y < theta_T <= Z:
                    G_T_dB = 10 * np.log10(params.G_T_max) + L_s - 25 * np.log10(theta_T / Y)
                else:
                    G_T_dB = L_F
                G_T = 10 ** (G_T_dB / 10)
                
                # 2. 接收天线增益G_R（论文公式4，ITU-R S.465-6）
                theta_R = np.random.uniform(0, 90)  # 接收天线离轴角（度）
                D = 0.4  # 用户天线孔径（m，论文：0.4m）
                theta_min = max(2, 144 * (D / params.lambda_c) ** (-1.09))  # 最小离轴角
                
                if theta_R <= theta_min:
                    G_R_dB = 10 * np.log10(params.G_R_max)
                elif theta_min < theta_R <= 48:
                    G_R_dB = 32 - 25 * np.log10(theta_R)
                else:
                    G_R_dB = -10
                G_R = 10 ** (G_R_dB / 10)
                
                # 3. 路径损耗（自由空间模型，论文公式2）
                d = params.sat_altitude / np.cos(np.random.uniform(0, np.pi/6))  # 斜距（仰角>30度）
                path_loss = (4 * np.pi * d / params.lambda_c) ** 2
                
                # 4. 最终信道增益
                h[n][j] = (G_T * G_R) / path_loss
        
        return h
    
    def _get_global_state(self):
        """获取全局状态（论文4.1.1）：[D; U; Φ; H]的向量化"""
        params = self.params
        N, J = params.N, params.J
        
        # D: N×J，NRT队列长度（数据包数）
        D = self.d.copy()
        # U: N×J，RT队列长度（数据包数）
        U = self.q.copy()
        # Φ: N×J，RT队列延迟（时隙，论文公式10）
        Phi = np.zeros((N, J))
        for n in range(N):
            for j in range(J):
                if self.q[n][j] == 0:
                    Phi[n][j] = 0
                else:
                    weighted_sum = np.sum(np.arange(1, params.T_ttl+1) * self.phi[n][j])
                    Phi[n][j] = weighted_sum / self.q[n][j]
        # H: N×J，信道增益
        H = self.h.copy()
        
        # 向量化并拼接为张量
        state_vec = np.concatenate([
            D.flatten(), U.flatten(), Phi.flatten(), H.flatten()
        ])
        return torch.tensor(state_vec, dtype=torch.float32)
    
    def _get_local_observation(self, n):
        """获取卫星n的局部观测（论文4.1.2）：[ξ; χ; ν; ζ]"""
        params = self.params
        M, J = params.M, params.J
        
        # 卫星n覆盖的全局小区索引
        global_cells = np.where(self.sat_coverage[n] == 1)[0]
        
        # 1. ξ: M×1，NRT队列长度（仅覆盖小区有值）
        xi = np.zeros(M)
        for j in range(J):
            m = global_cells[j]
            xi[m] = self.d[n][j]
        # 2. χ: M×1，RT队列长度
        chi = np.zeros(M)
        for j in range(J):
            m = global_cells[j]
            chi[m] = self.q[n][j]
        # 3. ν: M×1，RT队列延迟
        nu = np.zeros(M)
        for j in range(J):
            m = global_cells[j]
            if self.q[n][j] == 0:
                nu[m] = 0
            else:
                weighted_sum = np.sum(np.arange(1, params.T_ttl+1) * self.phi[n][j])
                nu[m] = weighted_sum / self.q[n][j]
        # 4. ζ: M×1，信道增益
        zeta = np.zeros(M)
        for j in range(J):
            m = global_cells[j]
            zeta[m] = self.h[n][j]
        
        # 拼接为局部观测张量
        obs_vec = np.concatenate([xi, chi, nu, zeta])
        return torch.tensor(obs_vec, dtype=torch.float32)
    
    def step(self, actions):
        """
        环境步进：执行波束跳变动作，更新状态并返回奖励（论文5.2）
        actions: list，actions[n] = 卫星n选择的波束模式索引（0~9）
        """
        params = self.params
        N, J = params.N, params.J
        T_slot = params.T_slot
        packet_size = params.packet_size
        bandwidth = params.bandwidth
        
        # 1. 计算每个卫星的服务小区与传输速率
        served_cells = [self.spatial_patterns[act % len(self.spatial_patterns)] for act in actions]
        rates = self._calculate_rates(served_cells)  # rates[n][j] = 卫星n对小区j的速率（bit/时隙）
        
        # 2. 更新队列状态与统计性能
        total_throughput = 0  # 总吞吐量（bit）
        total_delay = 0  # 总RT延迟（时隙）
        rt_count = 0  # 有RT业务的小区数
        
        for n in range(N):
            sc = served_cells[n]
            rate_n = rates[n]
            
            for j in range(J):
                # 计算当前小区的总数据包数（RT+NRT）
                total_packets = self.q[n][j] + self.d[n][j]
                if total_packets == 0:
                    continue
                
                # 计算当前时隙可传输的数据包数
                max_bits = rate_n[j]
                max_packets = int(max_bits / packet_size) if max_bits > 0 else 0
                if max_packets == 0:
                    continue
                
                # 优先传输RT业务（论文5.2节优先级规则）
                rt_transmit = min(self.q[n][j], max_packets)
                nrt_transmit = min(self.d[n][j], max_packets - rt_transmit)
                total_transmit = rt_transmit + nrt_transmit
                
                # 更新RT队列（老化+传输）
                self._update_rt_queue(n, j, rt_transmit)
                # 更新NRT队列
                self.d[n][j] = max(self.d[n][j] - nrt_transmit, 0)
                
                # 统计吞吐量与延迟
                total_throughput += total_transmit * packet_size
                if self.q[n][j] > 0:
                    weighted_sum = np.sum(np.arange(1, params.T_ttl+1) * self.phi[n][j])
                    total_delay += weighted_sum / self.q[n][j]
                    rt_count += 1
        
        # 3. 生成新的业务到达（RT+NRT，Poisson分布）
        self._generate_traffic_arrival()
        
        # 4. 计算奖励（论文公式18）
        reward = self._calculate_reward(total_throughput, total_delay, rt_count, served_cells)
        
        # 5. 获取下一个状态与观测
        next_state = self._get_global_state()
        next_obs = [self._get_local_observation(n) for n in range(N)]
        
        return next_state, next_obs, reward, total_throughput, total_delay / rt_count if rt_count > 0 else 0
    
    def _calculate_rates(self, served_cells):
        """计算每个卫星对小区的传输速率（论文公式5+香农公式）"""
        params = self.params
        N, J = params.N, params.J
        P_nk = params.P_sat / params.K_max  # 每个波束功率（均匀分配）
        sigma2 = params.kappa * params.T_noise * params.bandwidth  # 噪声功率
        rates = np.zeros((N, J))
        
        for n in range(N):
            sc = served_cells[n]
            for j in sc:
                # 有用信号功率
                signal = P_nk * self.h[n][j]
                # 星内干扰（同一卫星其他波束）
                intra_interf = sum([P_nk * self.h[n][j_prime] for j_prime in sc if j_prime != j])
                # 星间干扰（其他卫星所有波束）
                inter_interf = sum([P_nk * self.h[n_prime][j] for n_prime in range(N) if n_prime != n for j_prime in served_cells[n_prime]])
                
                # 计算SINR
                sinr = signal / (sigma2 + intra_interf + inter_interf)
                sinr = max(sinr, 1e-9)  # 避免log(0)
                
                # 速率计算（香农公式：bit/s → bit/时隙）
                rate_bps = params.bandwidth * np.log2(1 + sinr)
                rates[n][j] = rate_bps * params.T_slot
        
        return rates
    
    def _update_rt_queue(self, n, j, rt_transmit):
        """更新RT队列：老化（等待时间+1）、丢弃超时包、传输包（论文3.1节）"""
        params = self.params
        # 1. 所有RT数据包等待时间+1（右移）
        self.phi[n][j] = np.roll(self.phi[n][j], 1)
        self.phi[n][j][0] = 0  # 新到达包将在_generate_traffic_arrival中生成
        # 2. 丢弃超过TTL的数据包（最右侧元素置0）
        self.phi[n][j][-1] = 0
        # 3. 传输rt_transmit个包（从等待时间最长的开始）
        remaining = self.q[n][j] - rt_transmit
        if self.q[n][j] > 0 and remaining > 0:
            self.phi[n][j] = np.round(self.phi[n][j] * (remaining / self.q[n][j]))
        elif remaining <= 0:
            self.phi[n][j] = np.zeros(params.T_ttl)
        # 更新RT队列总长度
        self.q[n][j] = np.sum(self.phi[n][j])
    
    def _generate_traffic_arrival(self):
        """生成RT/NRT业务到达（Poisson分布，论文3.1节）"""
        params = self.params
        N, J = params.N, params.J
        T_slot = params.T_slot
        packet_size = params.packet_size
        max_packets_nrt = int(params.L_max / packet_size)
        
        for n in range(N):
            for j in range(J):
                # 1. RT业务到达
                rt_arrival_mbps = np.random.uniform(params.rt_arrival_min, params.rt_arrival_max)
                rt_arrival_bits = rt_arrival_mbps * 1e6 * T_slot
                rt_arrival_packets = int(rt_arrival_bits / packet_size)
                self.phi[n][j][0] = rt_arrival_packets  # 新到达包等待时间=0
                self.q[n][j] += rt_arrival_packets
                
                # 2. NRT业务到达（不超过队列上限）
                nrt_arrival_mbps = np.random.uniform(params.nrt_arrival_min, params.nrt_arrival_max)
                nrt_arrival_bits = nrt_arrival_mbps * 1e6 * T_slot
                nrt_arrival_packets = int(nrt_arrival_bits / packet_size)
                self.d[n][j] = min(self.d[n][j] + nrt_arrival_packets, max_packets_nrt)
    
    def _calculate_reward(self, total_throughput, total_delay, rt_count, served_cells):
        """计算奖励（论文公式18）：平衡吞吐量与延迟，加入干扰惩罚"""
        params = self.params
        # 1. 吞吐量项：(1-α)·Γ/Γ_norm
        gamma_term = (1 - params.alpha) * (total_throughput / params.Gamma_norm)
        # 2. 延迟项：-α·Ψ/Ψ_norm（Ψ为平均延迟）
        psi = total_delay / rt_count if rt_count > 0 else 0
        psi_term = -params.alpha * (psi / params.Psi_norm)
        # 3. 干扰惩罚：服务同一小区的卫星数（归一化）
        cell_sat_count = np.zeros(params.M)
        for n in range(params.N):
            global_cells = np.where(self.sat_coverage[n] == 1)[0]
            for j in served_cells[n]:
                m = global_cells[j]
                cell_sat_count[m] += 1
        penalty = np.sum(cell_sat_count > 1) / params.M  # 归一化惩罚
        
        return gamma_term + psi_term - penalty

# 测试函数（可选）
if __name__ == "__main__":
    from core.cell_sat_assoc import cell_satellite_association
    u_assoc, sat_coverage, _ = cell_satellite_association()
    env = SatelliteEnv(u_assoc, sat_coverage)
    state, obs = env.reset()
    actions = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 9颗卫星的动作
    next_state, next_obs, reward, throughput, delay = env.step(actions)
    print(f"初始状态维度：{state.shape}")
    print(f"局部观测维度：{obs[0].shape}")
    print(f"奖励：{reward:.4f}，吞吐量：{throughput/1e6:.2f} Mbit，延迟：{delay:.2f} ms")