import torch
import torch.nn as nn
import torch.optim as optim
from config.params import params

class AgentNetwork(nn.Module):
    """智能体网络（论文图4a）：输入局部观测+历史动作+智能体ID，输出Q值"""
    def __init__(self, input_dim, action_dim, hidden_dim=64):
        super(AgentNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)  # 处理时序信息
        self.fc2 = nn.Linear(hidden_dim, action_dim)
        self.relu = nn.ReLU()
    
    def forward(self, x, hidden_state=None):
        """
        x: (batch_size, seq_len, input_dim) 或 (input_dim,)
        hidden_state: (1, batch_size, hidden_dim) → GRU隐藏状态
        返回：Q值 (batch_size, seq_len, action_dim) 或 (action_dim,)，更新后的隐藏状态
        """
        if len(x.shape) == 1:
            x = x.unsqueeze(0).unsqueeze(0)  # 适配单样本输入
        
        # 第一层FC+ReLU
        out = self.relu(self.fc1(x))
        # GRU层
        if hidden_state is None:
            out, hidden = self.gru(out)
        else:
            out, hidden = self.gru(out, hidden_state)
        # 输出层：Q值
        q_values = self.fc2(out)
        
        # 适配输出形状（单样本时去除多余维度）
        if q_values.shape[0] == 1 and q_values.shape[1] == 1:
            q_values = q_values.squeeze(0).squeeze(0)
        return q_values, hidden

class MixingNetwork(nn.Module):
    """混合网络（论文图4c）：将智能体Q值混合为全局Q值，满足单调性约束"""
    def __init__(self, n_agents, hidden_dim=64):
        super(MixingNetwork, self).__init__()
        self.fc1 = nn.Linear(n_agents, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.elu = nn.ELU()  # 激活函数（论文图4c）
    
    def forward(self, q_values, weights1, bias1, weights2, bias2):
        """
        q_values: (batch_size, n_agents) 或 (n_agents,) → 智能体Q值
        weights1/bias1: 第一层权重/偏置（超网络生成）
        weights2/bias2: 第二层权重/偏置（超网络生成）
        返回：全局Q值 (batch_size, 1) 或 (1,)
        """
        if len(q_values.shape) == 1:
            q_values = q_values.unsqueeze(0)  # 适配单样本
        
        # 第一层：w1·Q + b1 → ELU激活
        out1 = torch.bmm(weights1, q_values.unsqueeze(2)).squeeze(2) + bias1
        out1 = self.elu(out1)
        # 第二层：w2·out1 + b2 → 全局Q值
        out2 = torch.bmm(weights2, out1.unsqueeze(2)).squeeze(2) + bias2
        return out2

class HyperNetwork(nn.Module):
    """超网络（论文图4d）：生成混合网络的权重，保证单调性约束（论文公式20-21）"""
    def __init__(self, state_dim, n_agents, hidden_dim=64):
        super(HyperNetwork, self).__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        
        # 生成w1（非负，论文公式21）
        self.w1_fc = nn.Linear(state_dim, hidden_dim * n_agents)
        self.abs_act = torch.abs  # 保证权重非负
        
        # 生成b1
        self.b1_fc = nn.Linear(state_dim, hidden_dim)
        
        # 生成w2（非负）
        self.w2_fc = nn.Linear(state_dim, hidden_dim)
        
        # 生成b2（两层FC+ReLU）
        self.b2_fc1 = nn.Linear(state_dim, hidden_dim)
        self.b2_fc2 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
    
    def forward(self, state):
        """
        state: (batch_size, state_dim) 或 (state_dim,) → 全局状态
        返回：混合网络的权重 (w1, b1, w2, b2)
        """
        if len(state.shape) == 1:
            state = state.unsqueeze(0)  # 适配单样本
        batch_size = state.shape[0]
        
        # 1. 生成w1: (batch_size, hidden_dim, n_agents)
        w1 = self.w1_fc(state).view(batch_size, self.hidden_dim, self.n_agents)
        w1 = self.abs_act(w1)  # 非负约束
        
        # 2. 生成b1: (batch_size, hidden_dim)
        b1 = self.b1_fc(state)
        
        # 3. 生成w2: (batch_size, 1, hidden_dim)
        w2 = self.w2_fc(state).view(batch_size, 1, self.hidden_dim)
        w2 = self.abs_act(w2)  # 非负约束
        
        # 4. 生成b2: (batch_size, 1)
        b2 = self.relu(self.b2_fc1(state))
        b2 = self.b2_fc2(b2)
        
        return w1, b1, w2, b2

def init_qmix_networks():
    """初始化QMIX网络与优化器（论文4.2节）"""
    N = params.N
    # 智能体网络输入维度：局部观测维度（4*M） + 动作空间维度（模式数） + 智能体ID维度（N）
    obs_dim = 4 * params.M
    action_dim = len([[0,5,10],[1,6,11],[2,7,12],[3,8,13],[4,9,14],[0,6,12],[1,7,13],[2,8,14],[3,9,0],[4,10,1]])  # 10种模式
    agent_input_dim = obs_dim + action_dim + N
    
    # 全局状态维度：4*N*J（D+U+Φ+H的向量化长度）
    state_dim = 4 * N * params.J
    
    # 初始化网络
    agent_net = AgentNetwork(agent_input_dim, action_dim)
    target_agent_net = AgentNetwork(agent_input_dim, action_dim)
    mixing_net = MixingNetwork(N)
    target_mixing_net = MixingNetwork(N)
    hyper_net = HyperNetwork(state_dim, N)
    target_hyper_net = HyperNetwork(state_dim, N)
    
    # 目标网络参数初始化（与当前网络一致）
    target_agent_net.load_state_dict(agent_net.state_dict())
    target_mixing_net.load_state_dict(mixing_net.state_dict())
    target_hyper_net.load_state_dict(hyper_net.state_dict())
    
    # 优化器（Adam，论文4.2.1）
    optimizer = optim.Adam([
        {'params': agent_net.parameters()},
        {'params': mixing_net.parameters()},
        {'params': hyper_net.parameters()}
    ], lr=params.lr)
    
    return {
        'agent': agent_net,
        'target_agent': target_agent_net,
        'mixing': mixing_net,
        'target_mixing': target_mixing_net,
        'hyper': hyper_net,
        'target_hyper': target_hyper_net,
        'optimizer': optimizer,
        'action_dim': action_dim,
        'agent_input_dim': agent_input_dim
    }

# 测试函数（可选）
if __name__ == "__main__":
    qmix_net = init_qmix_networks()
    # 测试智能体网络
    agent_net = qmix_net['agent']
    agent_input = torch.randn(1, qmix_net['agent_input_dim'])  # 单样本输入
    q_values, hidden = agent_net(agent_input)
    print(f"智能体网络输出Q值维度：{q_values.shape}")
    
    # 测试超网络与混合网络
    hyper_net = qmix_net['hyper']
    mixing_net = qmix_net['mixing']
    state = torch.randn(1, 4 * params.N * params.J)  # 单样本全局状态
    w1, b1, w2, b2 = hyper_net(state)
    q_agents = torch.randn(1, params.N)  # 单样本智能体Q值
    q_global = mixing_net(q_agents, w1, b1, w2, b2)
    print(f"混合网络输出全局Q值维度：{q_global.shape}")