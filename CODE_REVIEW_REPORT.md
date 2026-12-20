# 代码复核报告

复核范围：`brxngenerator/` 下的核心实现、训练/采样/优化入口、测试及辅助脚本。
复核方式：代码路径复查、关键公式与张量路径验证、现有测试和编译检查。
结论：现有冒烟测试通过，但当前测试没有覆盖若干会影响属性优化、ECC 训练和先验采样的关键行为。

## 已确认的问题

### 高优先级

1. **FM 到 QUBO 的转换与 FM 预测不等价**

   `TorchFM.forward()` 的 pairwise 项为
   `0.5 * ((xV)^2 - x^2(V^2))`，其中每个 `x_i * x_j` 交互只计一次。转换代码把完整的 `V @ V.T` 放入对称矩阵（`brxngenerator/core/binary_vae_utils.py:59-60,70`），而 `xᵀQx` 会把非对角项计两次。对所有 8 个三位二进制输入做数值比较，当前转换的最大绝对误差为 `2.7605042`；将非对角项减半后误差为 `4.7683716e-07`。因此求解器实际优化的目标不等于已训练 FM 的预测值。

2. **属性优化的目标方向反了**

   `prepare_dataset()` 将分数取负作为监督目标（`brxngenerator/core/binary_vae_utils.py:429`），新样本也以负分数追加训练（同文件 `:295`）；但默认 `IsingMachineSolver` 最大化 `xᵀQx`（同文件 `:78-80`）。因此在目标是“最大化属性分数”的配置下，优化器倾向于最大化负分数，也就是降低原始分数。即使先修正 QUBO 系数，这个方向问题仍然存在。

3. **ECC 训练分支切断重建损失到潜变量 logits 的梯度**

   ECC 分支对 Gumbel-Softmax 输出执行 `argmax`，再做 ECC 编解码和 `one_hot`（`brxngenerator/core/vae.py:261-269`）。这些离散操作没有从重建损失回到潜变量 logits 的梯度；ECC 一致性损失也基于 `argmax`，不能补回这条梯度路径。KL 项仍可训练编码器，所以不是编码器完全没有梯度，但 ECC 模式的重建目标无法按预期训练潜变量输出。

### 中优先级

4. **先验采样的潜变量格式与训练时不一致**

   训练时每个二进制潜变量位以两个类别的概率值展开后送入解码器（`brxngenerator/core/vae.py:251-256`；解码器输入宽度在 `brxngenerator/models/decoders/ftdecoder.py:25-26`）。`Evaluator.generate_discrete_latent()` 返回的是原始 0/1 位（`brxngenerator/chemistry/utils/evaluate.py:199-231`）。向量宽度相同，因此这不是必然的形状崩溃；问题在于每两个输入值没有遵循训练时的类别对表示，生成分布与训练分布不一致。启用 ECC 时，采样器还按完整 `latent_size` 初始化信息位，而 VAE 的 ECC 是按每个分支的 `binary_size` 配置（`brxngenerator/core/vae.py:128-137`、`evaluate.py:203-229`）。

5. **少于 10 个样本的 VAE 训练会得到空验证集**

   `trainvae.py:69` 使用 `len(data_pairs) // 10` 计算验证集大小，所以 0–9 个样本时验证集为空。训练循环仍调用 `validate()`（`trainvae.py:195`），而 `validate()` 会对空 DataLoader 计算统计量（`trainvae.py:311`），无法正常完成。这里确认的是训练切分问题；优化数据集的 90/10 切分并非所有少于 10 个样本的情况都会产生空测试集。

6. **硫和氟的原子特征被合并**

   `brxngenerator/models/networks/mpn.py:13` 中 `'S' 'F'` 缺少逗号，Python 会将相邻字符串拼成 `'SF'`。因此 S、F 原子都无法匹配元素集合中的独立类别，会落入 `unknown` 特征。

7. **一个分子指标路径报告的 novelty 不是真正的新颖性**

   `Evaluator._compute_molecule_metrics()` 将 `novelty` 直接赋值为 `uniqueness`（`brxngenerator/chemistry/utils/evaluate.py:436-437`），没有与训练集比较。另外，该方法在收集样本时已排除重复 SMILES，因此成功采满样本时 uniqueness 本身通常就是 1。该文件的 `novelty_and_uniqueness()` 另有基于训练集的计算，故问题限于上述指标路径，不代表全文件都没有真实 novelty 计算。

8. **ECE 指标使用预测结果充当真实标签**

   `brxngenerator/metrics/latent/latent_metrics.py:312-315` 设置 `ground_truth = predictions`，再计算 ECE。这样每个样本都会被视为预测正确，所得数值不能反映模型对真实标签的校准情况。

## 辅助脚本与条件性风险

- `fm_testing/test_fm_hyperparams.py:25,66-72,91` 依赖仓库中不存在的 `rxnft_vae` / `brxngenerator.core.data_loader`，且模型构造参数与当前 `bFTRXNVAE` 接口不符；该辅助脚本无法按当前仓库直接运行。
- `data/filter_dataset.py` 仍导入旧模块（文件开头），并在模块导入时执行筛选写文件（`:218`）。该脚本不适合作为当前包的可复用模块，且依赖旧代码布局。
- `sample.py:156`、`mainstream.py:73` 和 `evaluate.py:531` 对 checkpoint 使用未显式限制反序列化内容的 `torch.load()`。仓库允许 PyTorch 2.3 起的版本；对不可信 checkpoint，在较旧支持版本上存在 pickle 反序列化风险。只加载可信权重时，这不是一般运行故障。
- `trainvae.py:81` 创建了 `StepLR`，但训练循环中没有 `scheduler.step()`；因此当前定义的学习率衰减不会生效。是否为 bug 取决于预期训练策略。

## 已更正的初审误报

- **数据集编码保留 autograd 图：不成立。** `bFTRXNVAE.encode()` 使用 `argmax` 产出离散位（`brxngenerator/core/vae.py:182-205`），保存到 `latent_list` 的结果不保留编码器计算图。
- **优化子集少于 10 条必然产生空测试集：不成立。** 对 1–9 条数据，按当前 90/10 切分测试集非空；1 条数据时训练集为空。少于 10 条导致空验证集的问题仅在上文 VAE 训练切分中确认。
- **先验采样必然因形状不匹配崩溃：不成立。** 普通采样输出宽度与解码器输入宽度相同；确认的问题是潜变量表示语义/分布不匹配，而非必然的维度异常。
- **所有 novelty 计算都只是 uniqueness：不成立。** `novelty_and_uniqueness()` 另有训练集比较逻辑；误报限于 `_compute_molecule_metrics()`。

## 验证记录

- `uv run --extra dev pytest -q`：`6 passed`，有一条 RDKit 弃用警告。
- `uv run python -m compileall -q brxngenerator trainvae.py sample.py mainstream.py`：通过。
- FM/QUBO 枚举比较：当前矩阵最大误差 `2.7605042`；非对角项减半后的最大误差 `4.7683716e-07`。
- ECC `argmax` 梯度检查：离散结果 `requires_grad=False`。
- 未运行完整训练、采样或属性优化流程；冒烟测试通过不代表上述路径正确。
