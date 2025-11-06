import numpy as np
import torch
import matplotlib.pyplot as plt
from config.params import params
from core.satellite_env import SatelliteEnv
from core.cell_sat_assoc import cell_satellite_association
from core.qmix_networks import AgentNetwork, init_qmix_networks
from utils.utils import save_results, calculate_performance_gain

def load_trained_agent(agent_net_path):
    """加载指定路径的智能体网络"""
    qmix_net = init_qmix_networks()
    agent_net = qmix_net['agent']
    agent_net.load_state_dict(torch.load(agent_net_path))
    agent_net.eval()
    return agent_net, qmix_net['action_dim'], qmix_net['agent_input_dim']

def test_benchmark_algorithms(agent_net_path, exp_dir, test_episodes=100):
    """测试并将结果保存到实验目录"""
    # 初始化环境
    u_assoc, sat_coverage, _ = cell_satellite_association()
    env = SatelliteEnv(u_assoc, sat_coverage)
    qmix_agent, action_dim, _ = load_trained_agent(agent_net_path)
    N = params.N
    steps_per_episode = params.steps_per_episode
    
    # 定义基准算法（同之前）
    def random_bh(_):
        return [np.random.randint(action_dim) for _ in range(N)]
    
    def periodic_bh(_, step):
        return [(step // 3) % action_dim for _ in range(N)]
    
    def qlp_bh(env_instance):
        spatial_patterns = env_instance.spatial_patterns
        actions = []
        for n in range(N):
            queue_len = env_instance.q[n] + env_instance.d[n]
            top_j = np.argsort(queue_len)[::-1][:params.K_max]
            min_diff = float('inf')
            best_pattern = 0
            for idx, pattern in enumerate(spatial_patterns):
                diff = len(set(top_j) - set(pattern))
                if diff < min_diff:
                    min_diff = diff
                    best_pattern = idx
            actions.append(best_pattern)
        return actions
    
    def qdp_bh(env_instance):
        spatial_patterns = env_instance.spatial_patterns
        actions = []
        for n in range(N):
            delay = np.zeros(env_instance.J)
            for j in range(env_instance.J):
                if env_instance.q[n][j] == 0:
                    delay[j] = 0
                else:
                    weighted_sum = np.sum(np.arange(1, params.T_ttl+1) * env_instance.phi[n][j])
                    delay[j] = weighted_sum / env_instance.q[n][j]
            top_j = np.argsort(delay)[::-1][:params.K_max]
            min_diff = float('inf')
            best_pattern = 0
            for idx, pattern in enumerate(spatial_patterns):
                diff = len(set(top_j) - set(pattern))
                if diff < min_diff:
                    min_diff = diff
                    best_pattern = idx
            actions.append(best_pattern)
        return actions
    
    def uswg_bh(env_instance):
        spatial_patterns = env_instance.spatial_patterns
        actions = []
        alpha_uswg = 0.5
        for n in range(N):
            weight = np.zeros(env_instance.J)
            max_queue = params.L_max / params.packet_size
            for j in range(env_instance.J):
                demand = (env_instance.q[n][j] + env_instance.d[n][j]) / max_queue
                if env_instance.q[n][j] == 0:
                    delay = 0
                else:
                    weighted_sum = np.sum(np.arange(1, params.T_ttl+1) * env_instance.phi[n][j])
                    delay = (weighted_sum / env_instance.q[n][j]) / params.Psi_norm
                weight[j] = alpha_uswg * demand + (1 - alpha_uswg) * delay
            top_j = np.argsort(weight)[::-1][:params.K_max]
            min_diff = float('inf')
            best_pattern = 0
            for idx, pattern in enumerate(spatial_patterns):
                diff = len(set(top_j) - set(pattern))
                if diff < min_diff:
                    min_diff = diff
                    best_pattern = idx
            actions.append(best_pattern)
        return actions
    
    def qmix_bh(env_instance):
        actions = []
        last_actions = torch.zeros(N, action_dim)
        for n in range(N):
            obs = env_instance._get_local_observation(n)
            agent_id = torch.zeros(N)
            agent_id[n] = 1
            input_tensor = torch.cat([obs, last_actions[n], agent_id])
            
            with torch.no_grad():
                q_values, _ = qmix_agent(input_tensor)
                action = torch.argmax(q_values).item()
            actions.append(action)
        return actions
    
    # 算法列表
    algorithms = {
        "R-BH": lambda env, step: random_bh(env),
        "P-BH": lambda env, step: periodic_bh(env, step),
        "QLP-BH": lambda env, step: qlp_bh(env),
        "QDP-BH": lambda env, step: qdp_bh(env),
        "USWG-BH": lambda env, step: uswg_bh(env),
        "QMIX-BH": lambda env, step: qmix_bh(env)
    }
    
    # 测试并保存结果
    results = {alg: {'avg_throughput': 0.0, 'avg_delay': 0.0} for alg in algorithms}
    for alg_name, alg_func in algorithms.items():
        print(f"测试 {alg_name}...")
        total_throughput = 0.0
        total_delay = 0.0
        rt_count = 0
        
        for episode in range(test_episodes):
            env.reset()
            for step in range(steps_per_episode):
                actions = alg_func(env, step)
                _, _, _, throughput_bit, delay_slot = env.step(actions)
                total_throughput += throughput_bit / 1e6  # Mbit
                if delay_slot > 0:
                    total_delay += delay_slot * 1e3  # ms
                    rt_count += 1
        
        avg_throughput = total_throughput / (test_episodes * steps_per_episode)
        avg_delay = total_delay / rt_count if rt_count > 0 else 0.0
        results[alg_name]['avg_throughput'] = avg_throughput
        results[alg_name]['avg_delay'] = avg_delay
        print(f"{alg_name} 平均吞吐量：{avg_throughput:.2f} Mbit/时隙，平均延迟：{avg_delay:.2f} ms")
    
    # 保存测试结果到实验目录
    save_results(results, exp_dir)
    
    # 绘制性能对比图并保存
    plot_performance_comparison(results, exp_dir)
    return results

def plot_performance_comparison(results, exp_dir):
    """绘制性能对比图并保存到实验目录"""
    algs = list(results.keys())
    throughputs = [results[alg]['avg_throughput'] for alg in algs]
    delays = [results[alg]['avg_delay'] for alg in algs]
    
    colors = ['gray', 'lightblue', 'lightgreen', 'orange', 'pink', 'red']
    qmix_idx = algs.index("QMIX-BH")
    colors[qmix_idx] = 'red'
    
    plt.figure(figsize=(12, 5))
    # 吞吐量图
    plt.subplot(1, 2, 1)
    bars = plt.bar(algs, throughputs, color=colors, alpha=0.8)
    bars[qmix_idx].set_edgecolor('black')
    bars[qmix_idx].set_linewidth(2)
    plt.xlabel('Algorithm')
    plt.ylabel('Average Throughput (Mbit/时隙)')
    plt.title('Throughput Comparison')
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, throughputs):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                 f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    
    # 延迟图
    plt.subplot(1, 2, 2)
    bars = plt.bar(algs, delays, color=colors, alpha=0.8)
    bars[qmix_idx].set_edgecolor('black')
    bars[qmix_idx].set_linewidth(2)
    plt.xlabel('Algorithm')
    plt.ylabel('Average Delay (ms)')
    plt.title('Delay Comparison')
    plt.xticks(rotation=45)
    plt.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, delays):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                 f'{val:.2f}', ha='center', va='bottom', fontsize=9)
    
    plot_path = os.path.join(exp_dir, "performance_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"性能对比图已保存至：{plot_path}")

if __name__ == "__main__":
    # 示例：测试最近一次训练的模型
    import glob
    import os
    latest_exp = max(glob.glob(os.path.join("outputs", "QMIX-BH_*")), key=os.path.getctime)
    test_benchmark_algorithms(
        agent_net_path=os.path.join(latest_exp, "qmix_agent_net.pth"),
        exp_dir=latest_exp
    )