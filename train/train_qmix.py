import torch
import random
from collections import deque
from config.params import params
from core.satellite_env import SatelliteEnv
from core.cell_sat_assoc import cell_satellite_association
from core.qmix_networks import init_qmix_networks
from utils.utils import (
    create_experiment_dir,
    save_params,
    save_training_metrics,
    plot_training_log
)

def train_qmix(algorithm_name="QMIX-BH"):
    """
    优化后的QMIX训练函数：所有结果保存到outputs下的实验目录
    返回：训练好的模型、实验目录路径
    """
    # 1. 创建实验目录并保存参数
    exp_dir = create_experiment_dir(algorithm_name)
    save_params(exp_dir)  # 保存参数配置到config.json
    
    # 2. 初始化组件
    u_assoc, sat_coverage, _ = cell_satellite_association()
    env = SatelliteEnv(u_assoc, sat_coverage)
    qmix_net = init_qmix_networks()
    agent_net = qmix_net['agent']
    target_agent_net = qmix_net['target_agent']
    mixing_net = qmix_net['mixing']
    target_mixing_net = qmix_net['target_mixing']
    hyper_net = qmix_net['hyper']
    target_hyper_net = qmix_net['target_hyper']
    optimizer = qmix_net['optimizer']
    action_dim = qmix_net['action_dim']
    
    # 3. 训练配置
    N = params.N
    episodes = params.episodes
    steps_per_episode = params.steps_per_episode
    batch_size = params.batch_size
    gamma = params.gamma
    target_update_freq = params.target_update_freq
    replay_buffer_size = params.replay_buffer_size
    
    # 4. 经验回放池
    replay_buffer = deque(maxlen=replay_buffer_size)
    
    # 5. 探索率调度
    epsilon = params.epsilon_start
    epsilon_decay_step = (params.epsilon_start - params.epsilon_end) / params.epsilon_decay
    
    # 6. 训练日志
    log = {
        'episode_reward': [],
        'episode_loss': [],
        'epsilon': []
    }
    
    # 7. 开始训练
    agent_net.train()
    target_agent_net.eval()
    mixing_net.train()
    target_mixing_net.eval()
    hyper_net.train()
    target_hyper_net.eval()
    
    for episode in range(episodes):
        state, obs_list = env.reset()
        last_actions = torch.zeros(N, action_dim)
        episode_reward = 0.0
        episode_loss = 0.0
        
        for step in range(steps_per_episode):
            # 选择动作（ε-greedy）
            actions = []
            action_onehots = []
            for n in range(N):
                agent_id = torch.zeros(N)
                agent_id[n] = 1
                input_tensor = torch.cat([obs_list[n], last_actions[n], agent_id])
                
                with torch.no_grad():
                    q_values, _ = agent_net(input_tensor)
                
                if random.random() < epsilon:
                    action = random.randint(0, action_dim - 1)
                else:
                    action = torch.argmax(q_values).item()
                
                action_onehot = torch.zeros(action_dim)
                action_onehot[action] = 1
                actions.append(action)
                action_onehots.append(action_onehot)
            
            last_actions = torch.stack(action_onehots)
            
            # 环境步进
            next_state, next_obs_list, reward, _, _ = env.step(actions)
            episode_reward += reward
            
            # 存储经验
            replay_buffer.append((
                state, obs_list, torch.tensor(actions, dtype=torch.long), 
                torch.tensor(reward, dtype=torch.float32), next_state, next_obs_list,
                torch.tensor(False, dtype=torch.bool)
            ))
            
            # 更新状态
            state = next_state
            obs_list = next_obs_list
            
            # 经验回放训练
            if len(replay_buffer) >= batch_size:
                batch = random.sample(replay_buffer, batch_size)
                batch_state = torch.stack([item[0] for item in batch])
                batch_obs = [torch.stack([item[1][n] for item in batch]) for n in range(N)]
                batch_actions = torch.stack([item[2] for item in batch])
                batch_rewards = torch.stack([item[3] for item in batch]).unsqueeze(1)
                batch_next_state = torch.stack([item[4] for item in batch])
                batch_next_obs = [torch.stack([item[5][n] for item in batch]) for n in range(N)]
                batch_dones = torch.stack([item[6] for item in batch]).unsqueeze(1)
                
                # 计算当前Q值
                current_q_agents = []
                for n in range(N):
                    agent_id = torch.zeros(batch_size, N)
                    agent_id[:, n] = 1
                    last_actions_batch = torch.zeros(batch_size, action_dim)
                    input_tensor = torch.cat([batch_obs[n], last_actions_batch, agent_id], dim=1)
                    
                    q_values, _ = agent_net(input_tensor)
                    action_indices = batch_actions[:, n].unsqueeze(1)
                    current_q = q_values.gather(1, action_indices)
                    current_q_agents.append(current_q)
                
                current_q_agents = torch.cat(current_q_agents, dim=1)
                w1, b1, w2, b2 = hyper_net(batch_state)
                current_q_global = mixing_net(current_q_agents, w1, b1, w2, b2)
                
                # 计算目标Q值
                target_q_agents = []
                for n in range(N):
                    agent_id = torch.zeros(batch_size, N)
                    agent_id[:, n] = 1
                    last_actions_batch = torch.zeros(batch_size, action_dim)
                    input_tensor = torch.cat([batch_next_obs[n], last_actions_batch, agent_id], dim=1)
                    
                    with torch.no_grad():
                        target_q_values, _ = target_agent_net(input_tensor)
                        target_actions = torch.argmax(target_q_values, dim=1).unsqueeze(1)
                        target_q = target_q_values.gather(1, target_actions)
                    target_q_agents.append(target_q)
                
                target_q_agents = torch.cat(target_q_agents, dim=1)
                target_w1, target_b1, target_w2, target_b2 = target_hyper_net(batch_next_state)
                with torch.no_grad():
                    target_q_global = target_mixing_net(target_q_agents, target_w1, target_b1, target_w2, target_b2)
                
                # 修复：将布尔张量转换为浮点数后再进行减法运算
                y = batch_rewards + gamma * target_q_global * (1 - batch_dones.float())
                loss = torch.nn.MSELoss()(current_q_global, y.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                episode_loss += loss.item() / steps_per_episode
        
        # 更新探索率
        epsilon = max(params.epsilon_end, epsilon - epsilon_decay_step)
        
        # 更新目标网络
        if (episode + 1) % target_update_freq == 0:
            target_agent_net.load_state_dict(agent_net.state_dict())
            target_mixing_net.load_state_dict(mixing_net.state_dict())
            target_hyper_net.load_state_dict(hyper_net.state_dict())
            print(f"Episode {episode+1}: 目标网络已更新")
        
        # 记录日志
        log['episode_reward'].append(episode_reward)
        log['episode_loss'].append(episode_loss)
        log['epsilon'].append(epsilon)
        
        # 打印进度
        if (episode + 1) % 100 == 0:
            avg_reward = sum(log['episode_reward'][-100:]) / 100
            avg_loss = sum(log['episode_loss'][-100:]) / 100
            print(f"Episode {episode+1:4d} | Avg Reward: {avg_reward:6.2f} | Avg Loss: {avg_loss:.6f} | Epsilon: {epsilon:.3f}")
    
    # 8. 保存训练成果到实验目录
    model_path = os.path.join(exp_dir, "qmix_agent_net.pth")
    torch.save(agent_net.state_dict(), model_path)
    print(f"模型已保存至：{model_path}")
    
    # 保存训练指标和曲线
    save_training_metrics(log, exp_dir)
    plot_training_log(log, exp_dir)
    
    return agent_net, exp_dir

if __name__ == "__main__":
    train_qmix()