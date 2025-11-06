import argparse
import os
import sys
from train.train_qmix import train_qmix
from execute.test_qmix import test_benchmark_algorithms

def main():
    """
    QMIX-BH 主函数：支持训练、测试和训练+测试三种模式
    """
    parser = argparse.ArgumentParser(
        description="QMIX-BH: 卫星波束跳变调度（带实验目录管理）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 仅训练
  python main.py --mode train
  
  # 仅测试（需指定模型路径）
  python main.py --mode test --model-path outputs/QMIX-BH_20251105_153022/qmix_agent_net.pth
  
  # 训练后自动测试
  python main.py --mode train_test --test-episodes 100
        """
    )
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'test', 'train_test'],
                        help="运行模式：train（仅训练） / test（仅测试） / train_test（先训练后测试）")
    parser.add_argument('--model-path', type=str, default=None,
                        help="测试模式时使用的模型路径（如：outputs/QMIX-BH_20251105_153022/qmix_agent_net.pth）")
    parser.add_argument('--test-episodes', type=int, default=100,
                        help="测试的episode数（默认100）")
    
    args = parser.parse_args()
    
    # 确保outputs目录存在
    os.makedirs("outputs", exist_ok=True)
    
    exp_dir = None
    model_path = None
    
    try:
        # 训练模式
        if args.mode == 'train' or args.mode == 'train_test':
            print("="*60)
            print("开始QMIX-BH训练...")
            print("="*60)
            
            try:
                _, exp_dir = train_qmix()
                if exp_dir is None:
                    raise ValueError("训练函数未返回实验目录")
                
                model_path = os.path.join(exp_dir, "qmix_agent_net.pth")
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"训练后的模型文件不存在：{model_path}")
                
                print(f"\n训练完成！模型已保存至：{model_path}")
                
            except Exception as e:
                print(f"\n训练过程中发生错误：{str(e)}", file=sys.stderr)
                if args.mode == 'train':
                    raise  # 仅训练模式时直接抛出异常
                else:
                    print("训练失败，无法继续测试模式", file=sys.stderr)
                    return
        
        # 测试模式
        if args.mode == 'test' or args.mode == 'train_test':
            # 确定模型路径和实验目录
            if args.mode == 'test':
                # 仅测试模式：必须指定模型路径
                if not args.model_path:
                    raise ValueError("测试模式必须指定--model-path参数")
                
                model_path = args.model_path
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f"指定的模型文件不存在：{model_path}")
                
                exp_dir = os.path.dirname(os.path.abspath(model_path))
                if not os.path.exists(exp_dir):
                    raise FileNotFoundError(f"实验目录不存在：{exp_dir}")
            
            # train_test模式：使用训练生成的路径
            elif args.mode == 'train_test':
                if model_path is None or exp_dir is None:
                    raise ValueError("训练模式未成功，无法进行测试")
            
            print("\n" + "="*60)
            print("开始性能测试...")
            print(f"使用模型：{model_path}")
            print(f"测试episodes：{args.test_episodes}")
            print("="*60)
            
            try:
                test_benchmark_algorithms(
                    agent_net_path=model_path,
                    exp_dir=exp_dir,
                    test_episodes=args.test_episodes
                )
                print(f"\n测试完成！结果已保存至：{exp_dir}")
            except Exception as e:
                print(f"\n测试过程中发生错误：{str(e)}", file=sys.stderr)
                raise
        
        # 总结
        if exp_dir:
            print("\n" + "="*60)
            print("所有任务完成！")
            print(f"结果已保存至：{os.path.abspath(exp_dir)}")
            print("="*60)
        
    except KeyboardInterrupt:
        print("\n\n用户中断程序执行")
        sys.exit(1)
    except Exception as e:
        print(f"\n程序执行失败：{str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()