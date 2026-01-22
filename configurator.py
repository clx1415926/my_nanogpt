"""
简易配置器 - "穷人的配置系统"。
Poor Man's Configurator. Probably a terrible idea. 

这是一个简单但实用的配置管理方案，支持通过配置文件和命令行参数覆盖默认配置。

使用示例:
$ python train.py config/override_file.py --batch_size=32

这个命令会：
1. 首先运行 config/override_file.py 中的配置
2. 然后用命令行参数 batch_size=32 覆盖

工作原理:
这段代码会被其他脚本（如train.py）通过exec()执行:
>>> exec(open('configurator.py').read())

所以这不是一个Python模块，而是一段会在调用脚本的全局命名空间中执行的代码。
执行时，这段代码会修改调用脚本的globals()。

设计理念:
作者不喜欢复杂的配置系统，也不想在每个变量前都加上"config."前缀。
这个方案虽然不够优雅，但非常简单直接。
如果有人能想出更好的简单Python解决方案，欢迎提出！
"""

# ============================== 导入依赖 ==============================
import sys  # 系统模块，用于访问命令行参数
from ast import literal_eval  # 安全地解析Python字面值表达式

# ============================== 参数解析 ==============================
# 遍历所有命令行参数（跳过第一个参数，即脚本名）
for arg in sys.argv[1:]:
    if '=' not in arg:
        # ===== 情况1：配置文件 =====
        # 如果参数不包含'='，认为它是一个配置文件的路径
        # 配置文件不应该以'--'开头
        assert not arg.startswith('--')  # 验证格式
        config_file = arg  # 配置文件路径
        print(f"Overriding config with {config_file}:")  # 打印正在应用的配置文件
        # 打印配置文件内容（便于调试和日志记录）
        with open(config_file) as f:
            print(f.read())
        # 执行配置文件，这会修改调用脚本的globals()
        exec(open(config_file).read())
    else:
        # ===== 情况2：命令行参数 =====
        # 格式: --key=value
        assert arg.startswith('--')  # 验证必须以'--'开头
        
        # 解析key和value
        key, val = arg.split('=')  # 按'='分割
        key = key[2:]  # 移除'--'前缀
        
        # 检查key是否在当前全局变量中存在
        if key in globals():
            try:
                # 尝试将value解析为Python字面值
                # 这支持bool、int、float等类型
                # 例如: --batch_size=32 -> int(32)
                #       --compile=False -> bool(False)
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                # 如果解析失败，保持为字符串
                # 例如: --wandb_run_name=my_experiment -> str("my_experiment")
                attempt = val
            
            # 类型检查：确保新值的类型与原始默认值的类型一致
            # 这可以防止意外的类型错误
            assert type(attempt) == type(globals()[key])
            
            # 应用覆盖
            print(f"Overriding: {key} = {attempt}")  # 打印覆盖信息
            globals()[key] = attempt  # 修改全局变量
        else:
            # 如果key不存在于全局变量中，抛出错误
            # 这可以防止拼写错误导致的静默失败
            raise ValueError(f"Unknown config key: {key}")