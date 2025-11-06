import numpy as np
from config.params import params

def cell_satellite_association():
    """
    小区-卫星关联：论文算法1的实现
    返回：
        u: (M, N) 关联矩阵，u[m][n]=1表示小区m关联卫星n
        sat_coverage: (N, M) 覆盖矩阵，sat_coverage[n][m]=1表示卫星n覆盖小区m
        sat_load: (N,) 卫星负载（Mbps）
    """
    N, M, J = params.N, params.M, params.J
    mu = params.mu
    Imax = 100  # 最大迭代次数（论文未明确，设为100以保证收敛）
    
    # 1. 生成每个小区的总业务需求（RT+NRT，论文公式7中的π_m）
    pi = np.zeros(M)
    for m in range(M):
        rt = np.random.uniform(params.rt_arrival_min, params.rt_arrival_max)
        nrt = np.random.uniform(params.nrt_arrival_min, params.nrt_arrival_max)
        pi[m] = rt + nrt  # 小区m的总业务需求（Mbps）
    
    # 2. 生成卫星覆盖矩阵（满足论文3.1节多覆盖特性）
    sat_coverage = np.zeros((N, M), dtype=int)
    for n in range(N):
        # 每个卫星随机覆盖J个不重复小区，保证小区被多卫星覆盖
        covered_cells = np.random.choice(M, J, replace=False)
        sat_coverage[n][covered_cells] = 1
    
    # 3. 预分配阶段：贪心分配以平衡负载（论文算法1步骤1-9）
    u = np.zeros((M, N), dtype=int)  # 关联矩阵
    sat_load = np.zeros(N)  # 卫星n的当前负载（Mbps）
    
    # 按小区业务需求降序排序（优先分配高需求小区）
    sorted_cells = np.argsort(pi)[::-1]
    
    for m in sorted_cells:
        # 找到覆盖小区m的卫星集合
        candidate_sats = [n for n in range(N) if sat_coverage[n][m] == 1]
        if not candidate_sats:
            continue  # 理论上不存在无覆盖小区
        
        # 选择负载最小的卫星分配
        n_star = min(candidate_sats, key=lambda n: sat_load[n])
        u[m][n_star] = 1
        sat_load[n_star] += pi[m]
    
    # 4. 迭代阶段：调整关联以减小负载差+避免多服务小区（论文算法1步骤10-27）
    def calculate_objective(S, u_matrix):
        """计算目标函数Υ（论文公式7）：Υ = Δ/Δ_norm + μ·Ξ/Ξ_norm"""
        Delta = np.max(S) - np.min(S)  # 卫星间负载差
        Xi = np.sum(np.sum(u_matrix, axis=1) > 1)  # 多服务小区数（被多个卫星覆盖的小区）
        return (Delta / params.Delta_norm) + mu * (Xi / params.Xi_norm)
    
    # 初始目标函数值
    Upsilon_last = calculate_objective(sat_load, u)
    Iter = 0
    
    while Iter < Imax:
        # 按卫星负载降序排序，找到负载最高（n_high）与最低（n_low）的卫星
        sorted_sats = np.argsort(sat_load)[::-1]
        n_high = sorted_sats[0]
        n_low = sorted_sats[-1]
        
        # 找到仅关联n_high且被n_low覆盖的小区集合F
        F = []
        for m in range(M):
            if u[m][n_high] == 1 and u[m][n_low] == 0 and sat_coverage[n_low][m] == 1:
                F.append(m)
        
        if not F:
            break  # 无可用调整小区，收敛
        
        # 选择调整后负载差最小的小区m*
        Delta_current = sat_load[n_high] - sat_load[n_low]
        min_gap = float('inf')
        m_star = -1
        for m in F:
            # 调整后n_high负载减少pi[m]，n_low负载增加pi[m]
            new_gap = (sat_load[n_high] - pi[m]) - (sat_load[n_low] + pi[m])
            if abs(new_gap) < min_gap:
                min_gap = abs(new_gap)
                m_star = m
        
        if m_star == -1:
            break
        
        # 执行调整：将m_star从n_high关联到n_low
        u[m_star][n_high] = 0
        u[m_star][n_low] = 1
        sat_load[n_high] -= pi[m_star]
        sat_load[n_low] += pi[m_star]
        
        # 检查目标函数是否下降，未下降则收敛
        Upsilon_current = calculate_objective(sat_load, u)
        if Upsilon_current >= Upsilon_last:
            break
        Upsilon_last = Upsilon_current
        Iter += 1
    
    return u, sat_coverage, sat_load

# 测试函数（可选）
if __name__ == "__main__":
    u_assoc, sat_coverage, sat_load = cell_satellite_association()
    print(f"小区-卫星关联完成：")
    print(f"卫星平均负载：{np.mean(sat_load):.2f} Mbps")
    print(f"卫星负载差：{np.max(sat_load)-np.min(sat_load):.2f} Mbps")
    print(f"多服务小区数：{np.sum(np.sum(u_assoc, axis=1) > 1)}")