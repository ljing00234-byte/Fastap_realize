# 与 BRDiv 队友训练共享 ego

这一轮冻结已生成的八成员 BRDiv 队友库，训练一份共享 PPO ego。ego 固定为环境的 `agent_0`，伙伴来自八个成员各自的 `agent_1` 策略。它不是八个专门伙伴，也不是原论文 ad-hoc learner 的完整复现。

## 预先固定的设置

| 项目 | 设置 |
| --- | --- |
| 源队友库 | `outputs/brdiv_counter_circuit_k8_seed7_20261208` 的八个 role1 策略 |
| 环境 | 原 JaxMARL Counter Circuit，`random_reset=False`，400 步一回合 |
| 训练对象 | 一个前馈 PPO ActorCritic，actor／critic 均为两层 256 单元 tanh |
| 输入 | ego 的 canonical observation；无队友编号，无脚本策略／做法标签 |
| 采样 | 每回合从八个队友中均匀抽样，回合内队友身份不变 |
| 冻结 | BRDiv 原 ReLU Actor 与参数保持不变，优化器只更新 ego |
| 预算 | 200M 实际环境交互，128 环境 × 128 rollout，向上取整到完整更新 |
| PPO | 4 epochs、4 minibatches；初始学习率 2.5e-4，线性退火；其余沿用现有 PPO 实现 |
| 训练种子 | 7，单训练种子 |
| 塑形 | 原环境双方塑形之和，前 100M 线性退至零，后半程仅原始出餐奖励 |
| 检查点 | 每 25M 保存完整 runner、ego 权重和每队友 16 回合评估 |
| 最终评估 | 从磁盘重载，同八个训练队友各 100 回合，只记录原始团队回报 |
| 对照 | 相同新评估 key 下的随机 ego、等待 ego；另列原 BRDiv 自配对历史均值作参考 |
| 回放 | 每个队友一个训练前固定独立种子的回合，不按成绩挑选 |

原 BRDiv 自配对分数是已学习候选搭档的参考表现，不能当作最佳响应或最优上界，也不把旧评估与本次评估声称为严格配对的随机流。每回合原始团队奖励只取一次，不把两个玩家返回的同一奖励重复求和。

## 启动与恢复

```bash
source scripts/nest-env.sh
envs/nest/bin/python -B scripts/run_brdiv_ego.py outputs/brdiv_ego_k8_seed7_20261209 \
  --population-dir outputs/brdiv_counter_circuit_k8_seed7_20261208 \
  --total-steps 200000000 --seed 7 --num-envs 128 --rollout-length 128 \
  --hidden-size 256 --checkpoint-interval 25000000 --log-interval 50 \
  --eval-episodes 100 --validation-episodes 16 --expected-peak-mib 8192
```

恢复时保留同一配置并加 `--resume`。身份记录包含源队友文件哈希、实现源码哈希、训练和评估设置；配置或源模型变化时拒绝直接接续。GPU 2 启动器会重新核对 UUID、剩余显存、共享预算和其他本项目任务的预约峰值。所有路径及缓存留在项目 SSD；输出和模型不提交 Git。

## 解释范围

这是**训练队友库内**的合作能力验证。每队友原始样本、正回报率与低分回合都保留，报告 `X/8` 通过基本出餐门槛（平均至少 20 分且至少 80% 回合有出餐）。该门槛不能证明稳定高产、收敛、另一角色兼容、未见队友泛化或 NEST 的三项动机。固定地图中评估随机性主要来自动作采样；100 个回合不是 100 张地图，也不是 100 个训练随机种子。
