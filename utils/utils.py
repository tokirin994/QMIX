import os
import json
import time
import pandas as pd
import matplotlib.pyplot as plt
from config.params import params

def create_experiment_dir(algorithm_name="QMIX-BH"):
    """
    创建实验目录：outputs/[algorithm_name]_[timestamp]
    返回：实验目录路径
    """
    # 生成时间戳（年月日_时分秒）
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    # 实验目录名
    exp_dir = os.path.join("outputs", f"{algorithm_name}_{timestamp}")
    # 创建目录（递归创建父目录）
    os.makedirs(exp_dir, exist_ok=True)
    print(f"实验目录已创建：{exp_dir}")
    return exp_dir

def save_params(exp_dir):
    """将训练参数保存为JSON文件（位于实验目录下）"""
    # 提取params对象的所有属性
    param_dict = {
        attr: getattr(params, attr) 
        for attr in dir(params) 
        if not attr.startswith("__") and not callable(getattr(params, attr))
    }
    # 保存为JSON
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(param_dict, f, indent=4, default=str)  # default=str处理numpy类型
    print(f"参数配置已保存至：{os.path.join(exp_dir, 'config.json')}")

def save_training_metrics(log, exp_dir):
    """保存训练指标（奖励、损失、探索率）为CSV文件"""
    df = pd.DataFrame({
        "episode": range(1, len(log['episode_reward'])+1),
        "reward": log['episode_reward'],
        "loss": log['episode_loss'],
        "epsilon": log['epsilon']
    })
    csv_path = os.path.join(exp_dir, "training_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"训练指标已保存至：{csv_path}")

def plot_training_log(log, exp_dir):
    """绘制训练曲线并保存到实验目录"""
    plt.figure(figsize=(12, 5))
    
    # 奖励曲线
    plt.subplot(1, 2, 1)
    plt.plot(log['episode_reward'], label='Episode Reward', alpha=0.5)
    # 平滑曲线（窗口=50）
    if len(log['episode_reward']) >= 50:
        smooth_reward = [sum(log['episode_reward'][i-49:i+1])/50 for i in range(49, len(log['episode_reward']))]
        plt.plot(range(50, len(log['episode_reward'])+1), smooth_reward, label='Smooth Reward (window=50)', color='red')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('QMIX Training Reward')
    plt.legend()
    plt.grid(True)
    
    # 损失曲线
    plt.subplot(1, 2, 2)
    plt.plot(log['episode_loss'], label='Episode Loss', color='orange', alpha=0.5)
    # 平滑曲线（窗口=50）
    if len(log['episode_loss']) >= 50:
        smooth_loss = [sum(log['episode_loss'][i-49:i+1])/50 for i in range(49, len(log['episode_loss']))]
        plt.plot(range(50, len(log['episode_loss'])+1), smooth_loss, label='Smooth Loss (window=50)', color='red')
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.title('QMIX Training Loss')
    plt.legend()
    plt.grid(True)
    
    # 保存图片
    plot_path = os.path.join(exp_dir, "training_log.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()  # 关闭画布释放内存
    print(f"训练曲线已保存至：{plot_path}")

def save_results(results, exp_dir):
    """保存测试结果为JSON和CSV"""
    # JSON格式
    json_path = os.path.join(exp_dir, "test_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    # CSV格式
    df = pd.DataFrame(results).T
    df.reset_index(inplace=True)
    df.rename(columns={'index': 'Algorithm'}, inplace=True)
    csv_path = os.path.join(exp_dir, "test_results.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"测试结果已保存至：{json_path} 和 {csv_path}")

def calculate_performance_gain(results, base_alg="R-BH"):
    """计算相对基准算法的性能增益"""
    if base_alg not in results:
        raise ValueError(f"基准算法 {base_alg} 不在结果中")
    
    base_tp = results[base_alg]['avg_throughput']
    base_delay = results[base_alg]['avg_delay']
    
    gain = {}
    for alg in results:
        if alg == base_alg:
            gain[alg] = {'throughput_gain(%)': 0.0, 'delay_gain(%)': 0.0}
            continue
        
        # 吞吐量增益（正表示提升）
        tp_gain = (results[alg]['avg_throughput'] - base_tp) / base_tp * 100
        # 延迟增益（负表示降低，更优）
        delay_gain = (results[alg]['avg_delay'] - base_delay) / base_delay * 100
        
        gain[alg] = {
            'throughput_gain(%)': round(tp_gain, 2),
            'delay_gain(%)': round(delay_gain, 2)
        }
    
    return gain