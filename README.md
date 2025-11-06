QMIX-BH/
├── config/                # 配置模块：存储论文定义的系统与训练参数
│   └── params.py
├── core/                  # 核心算法模块：实现论文核心逻辑
│   ├── cell_sat_assoc.py  # 小区-卫星关联算法（论文算法1）
│   ├── satellite_env.py   # 卫星通信环境模拟（MDP状态生成）
│   └── qmix_networks.py   # QMIX网络架构（论文图4）
├── train/                 # 训练模块：QMIX集中式训练（论文算法2）
│   └── train_qmix.py
├── test/                  # 测试模块：与论文基准算法对比
│   └── test_qmix.py
├── utils/                 # 工具模块：辅助函数（日志、绘图等）
│   └── utils.py
├── main.py                # 项目入口：一键执行训练/测试
└── requirements.txt       # 依赖库清单