from scripts.run_pretrain_enhancement import Run_Pretrain_Enhancement
from scripts.run_fasterrcnn import run_fasterrcnn
from scripts.run_multitask_model import run_multitask_model
from configs.main_config import MainConfig

def main():
    # 获取配置文件参数信息
    script_name = MainConfig.SCRIPT_TO_RUN
    print(f"选择运行脚本: {script_name}")
    
    params = MainConfig.get_params(script_name)
    
    # 运行对应脚本
    if script_name == 'pretrain_enhancement':
        Run_Pretrain_Enhancement(**params)
    elif script_name == 'fasterrcnn':
        run_fasterrcnn(**params)
    elif script_name == 'multitask_model':
        run_multitask_model(**params)
    else:
        print("未知的脚本名称，无法运行。")

if __name__ == '__main__':
    main()
    print("所有程序结束。")