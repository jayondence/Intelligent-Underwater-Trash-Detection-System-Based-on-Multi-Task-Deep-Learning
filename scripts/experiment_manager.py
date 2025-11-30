# scripts/experiment_manager.py - 更新导入部分
"""实验管理脚本 - 使用绝对导入"""
import argparse

# 使用绝对导入
from utils1.experiment import ExperimentManager, ExperimentComparator
from utils1.logging import setup_logging, get_logger
from pathlib import Path
import yaml

def main():
    parser = argparse.ArgumentParser(description='实验管理工具')
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # list 命令
    list_parser = subparsers.add_parser('list', help='列出所有实验')
    list_parser.add_argument('--name', type=str, help='筛选特定名称的实验')
    list_parser.add_argument('--details', action='store_true', help='显示详细信息')
    
    # compare 命令
    compare_parser = subparsers.add_parser('compare', help='比较实验')
    compare_parser.add_argument('experiments', nargs='+', help='要比较的实验名称')
    compare_parser.add_argument('--output-dir', type=str, default='comparison_results', 
                               help='输出目录')
    
    # info 命令
    info_parser = subparsers.add_parser('info', help='显示实验详细信息')
    info_parser.add_argument('experiment', type=str, help='实验名称')
    
    # clean 命令
    clean_parser = subparsers.add_parser('clean', help='清理实验')
    clean_parser.add_argument('--dry-run', action='store_true', help='预览将要删除的内容')
    clean_parser.add_argument('--keep-count', type=int, default=3, 
                            help='每个实验保留的最新版本数量')
    
    args = parser.parse_args()
    
    # 初始化日志
    logger = get_logger('experiment_manager')
    
    manager = ExperimentManager()
    comparator = ExperimentComparator()
    
    if args.command == 'list':
        list_experiments(manager, args)
    elif args.command == 'compare':
        compare_experiments(comparator, args)
    elif args.command == 'info':
        show_experiment_info(manager, args)
    elif args.command == 'clean':
        clean_experiments(manager, args)
    else:
        parser.print_help()

def list_experiments(manager: ExperimentManager, args):
    """列出实验"""
    experiments = manager.list_experiments(args.name)
    
    if not experiments:
        print("未找到实验")
        return
    
    print(f"\n找到 {len(experiments)} 个实验:\n")
    
    for i, exp in enumerate(experiments, 1):
        print(f"{i}. {exp['name']} - {exp['version_time']}")
        print(f"   创建时间: {exp.get('created_time', '未知')}")
        print(f"   路径: {exp['path']}")
        
        if args.details:
            # 显示更多详细信息
            exp_dir = Path(exp['path'])
            config_path = exp_dir / 'configs' / 'experiment_config.yaml'
            if config_path.exists():
                print(f"   配置: {config_path}")
            
            # 检查训练结果
            results_path = exp_dir / 'training_results.json'
            if results_path.exists():
                print(f"   训练结果: ✓")
            
            # 检查评估结果
            eval_dir = exp_dir / 'evaluations'
            if eval_dir.exists() and any(eval_dir.iterdir()):
                print(f"   评估结果: ✓")
        
        print()

def compare_experiments(comparator: ExperimentComparator, args):
    """比较实验"""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"比较实验: {', '.join(args.experiments)}")
    print(f"输出目录: {output_dir}\n")
    
    report_path = comparator.generate_comparison_report(args.experiments, output_dir)
    
    # 显示简要结果
    print("比较完成! 生成的报告:")
    print(f"- 详细报告: {report_path}")
    print(f"- 文本摘要: {output_dir / 'experiment_comparison_summary.txt'}")
    
    # 显示文本摘要内容
    text_report_path = output_dir / 'experiment_comparison_summary.txt'
    if text_report_path.exists():
        print("\n" + "="*50)
        print("比较摘要:")
        print("="*50)
        with open(text_report_path, 'r', encoding='utf-8') as f:
            print(f.read())

def show_experiment_info(manager: ExperimentManager, args):
    """显示实验详细信息"""
    experiments = manager.list_experiments(args.experiment)
    
    if not experiments:
        print(f"未找到实验: {args.experiment}")
        return
    
    # 显示所有版本
    print(f"\n实验: {args.experiment}")
    print("=" * 60)
    
    for i, exp in enumerate(experiments, 1):
        print(f"\n版本 {i}: {exp['version_time']}")
        print(f"创建时间: {exp.get('created_time', '未知')}")
        print(f"路径: {exp['path']}")
        
        exp_dir = Path(exp['path'])
        
        # 显示检查点信息
        checkpoint_dir = exp_dir / 'checkpoints'
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pth"))
            print(f"检查点数量: {len(checkpoints)}")
            if checkpoints:
                latest = manager.get_best_checkpoint(exp_dir) or checkpoints[-1]
                print(f"最佳检查点: {latest.name}")
        
        # 显示评估结果
        eval_dir = exp_dir / 'evaluations'
        if eval_dir.exists():
            eval_files = list(eval_dir.glob("*.json"))
            print(f"评估结果: {len(eval_files)} 个文件")
        
        print("-" * 40)

def clean_experiments(manager: ExperimentManager, args):
    """清理实验"""
    experiments = manager.list_experiments()
    
    if not experiments:
        print("没有可清理的实验")
        return
    
    # 按实验名称分组
    experiments_by_name = {}
    for exp in experiments:
        name = exp['name']
        if name not in experiments_by_name:
            experiments_by_name[name] = []
        experiments_by_name[name].append(exp)
    
    to_delete = []
    
    for name, exp_list in experiments_by_name.items():
        # 按创建时间排序
        exp_list.sort(key=lambda x: x.get('created_time', ''), reverse=True)
        
        # 保留指定数量的最新版本
        keep_count = min(args.keep_count, len(exp_list))
        to_keep = exp_list[:keep_count]
        to_delete.extend(exp_list[keep_count:])
    
    if not to_delete:
        print("没有需要清理的实验版本")
        return
    
    print(f"将要删除 {len(to_delete)} 个实验版本:\n")
    
    for exp in to_delete:
        print(f"- {exp['name']} - {exp['version_time']}")
        print(f"  路径: {exp['path']}")
    
    if args.dry_run:
        print(f"\n预览模式 - 不会实际删除")
        return
    
    confirmation = input(f"\n确认删除以上 {len(to_delete)} 个实验版本? (y/N): ")
    if confirmation.lower() != 'y':
        print("取消删除")
        return
    
    # 执行删除
    deleted_count = 0
    for exp in to_delete:
        try:
            exp_path = Path(exp['path'])
            if exp_path.exists():
                import shutil
                shutil.rmtree(exp_path)
                print(f"删除: {exp_path}")
                deleted_count += 1
        except Exception as e:
            print(f"删除失败 {exp['path']}: {e}")
    
    print(f"\n删除完成! 共删除 {deleted_count} 个实验版本")

if __name__ == '__main__':
    main()