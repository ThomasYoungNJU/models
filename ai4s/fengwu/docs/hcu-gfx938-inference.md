# BW1101 / gfx938 推理发行说明

部署用同一源码包，基础Torch2.10.0/HIP6.3.26093/Triton3.5.0和厂商FlagGems不升级。
数学与调度来自已验收full_parallel40：配对RoPE、窗口/掩码融合、缓存常量、FP64设备反归一化、选择性矩阵、残差归一化及两线程私有流。
模块位于fengwu_gems/inference/hcu；生命周期和硬件/资产/源码准入在utils/hcu_infer_opt/gfx938.py。运行不依赖研究TempFile和试验JSON。

参数、输入、输出FP32，AMP关闭。选择性矩阵使用已接受的TF32-RNE/private XF32或缩放RNE临时运输，FP32累加/输出，未匹配及范围不符回FG原路径；不声称IEEE逐位相同，更不是将模型改为FP16。
厂商BLAS及RNE打包本身不算FG；项目实际执行数学核与厂商FG合并，独立固定20类覆盖证据17/20=85%，原16类保留。种类覆盖不等于时间或FLOPs覆盖。

宿主仍在/public-flash/yanglei/FengWu/networks执行./applepen.sh <空闲物理卡>。默认FG on、项目推理优化on、170T分母；FENGWU_HCU_INFER_OPT=off仅关闭项目推理补丁，保留FG。
正式40步之前先完成一次性组件检查/准备及额外空跑；日志末尾显著显示GPU上纯计算时间和Inference loop total端到端，普通CPU D2H不计计算，FP64设备数学计入。
170T比较下验收历史40步26.1735958947s、MFU14.6443%，相对H10017.7746%为82.3889%；正式入口重新验收结果以外部部署台账为准。

两机推理站点指向1.0.6不可变发行目录。训练站点及已运行1.0.5长训练原封不动；本次不是训练优化或400轮提交。
gfx938_contract.json只冻结已验收源码和4项输入资产；release.json冻结完整发行包。任何数学核变化须重新进行数值和覆盖验证，不靠刷新manifest获得资格。
