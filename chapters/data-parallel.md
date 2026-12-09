# 第 7 章 · 数据并行与训练状态切分

模型在一张 GPU 上能训练，只是跑完整个训练集太慢。这时可以给第二张卡也放一份模型，让两张卡同时处理不同样本，这就是**数据并行**（DP）。但两张卡各自都要放下完整的权重、梯度和优化器状态。一旦这三项超过单卡显存，即使每卡只读一条样本也无济于事。ZeRO 把这些状态分给各卡保存，每张卡只更新自己负责的参数。

## 7.1 数据并行的训练步与显存瓶颈

### 分摊样本以缩短训练时间

假设一次更新要用 16 条等长样本，一张 GPU 每次只能处理 8 条。这 8 条样本一起做一次前向和反向，称为一个**微批**。单卡要先后跑两个微批，用两张卡则可以各跑一个。两边算完后，更新还要等梯度同步完成，这段等待也要算进训练时间。

[图 7-1](data-parallel.md#fig-7-1) 中，每张卡由一个训练进程控制，rank 0、rank 1 是这两个进程在组内的编号。两边从相同的权重和优化器状态出发，各算自己那 8 条样本的梯度，用合并后的梯度各自更新模型。这就是本章使用的**分布式数据并行**（DDP）。[《动手学深度学习》多 GPU 训练](https://zh-v2.d2l.ai/chapter_computational-performance/multiple-gpus.html)

<span id="fig-7-1"></span>

[![处理同一批 16 条样本](../figures/dp-parallel-microbatches.svg)](../figures/dp-parallel-microbatches.svg)

*图 7-1　固定每次更新的样本数。单卡先后处理两个微批，两卡分别处理一个微批。块只表示执行顺序。*

### 从平均损失推导梯度同步

先看每卡一条样本的情况。设每条样本的损失只依赖自己的输入、标签和两卡共用的权重 $W$。记 rank $r$ 的损失为 $L^{(r)}$，它对全部参数求出的本地梯度为 $g^{(r)}=\nabla_W L^{(r)}$。如果目标是两条样本损失的平均值，对这个平均值求导，就得到两份本地梯度的平均值。

$$
\begin{aligned}
L &= \tfrac12\big(L^{(0)}+L^{(1)}\big) \\
\nabla_W L &= \tfrac12\big(\nabla_W L^{(0)}+\nabla_W L^{(1)}\big) \\
            &= (g^{(0)}+g^{(1)})/2
\end{aligned}\tag{7-1}
$$

[图 7-2](data-parallel.md#fig-7-2) 中，$W=[1,2,3,4]$。梯度的上标 $(r)$ 指哪张卡算的，下标 $j$ 指哪个权重。对第一个权重 $w_0$，rank 0 算得 $g^{(0)}_0=1$，rank 1 算得 $g^{(1)}_0=5$。AllReduce 按坐标求和，两卡各拿到 6，再除以样本数 2，得到同一个平均梯度分量 $g_0=3$。按实数手算，学习率为 0.1 时，两卡都把这个权重从 1 更新到 0.7。[数据并行与平均损失的推导](https://zhuanlan.zhihu.com/p/1904506837543420662)

<span id="fig-7-2"></span>

[![两卡的一次平均梯度更新](../figures/dp-replicated-step.svg)](../figures/dp-replicated-step.svg)

*图 7-2　两卡归约同一坐标的梯度，各自更新到相同的权重。*

### 样本分配与每步的本地状态

训练集按采样顺序过一遍称为一个 epoch，其中通常会做多次参数更新。各卡先采用同一份洗牌顺序，再按 rank 交替取样。[图 7-3](data-parallel.md#fig-7-3) 的第五条样本分给了 rank 0。为让两边都能走完第三步，rank 1 从排列开头再取一条。

<span id="fig-7-3"></span>

[![同一 epoch 的样本归属与本地状态](../figures/dp-epoch-placement.svg)](../figures/dp-epoch-placement.svg)

*图 7-3　补齐时样本 2 本轮出现两次。丢尾时两卡都在第二步结束，样本 3 本轮缺席。*

第一步，rank 0 用样本 2、rank 1 用样本 4，各自读取完整权重 $W_t$。各卡保存自己样本的激活，得到不同的本地梯度。同步后，两卡用相同的全局梯度更新完整模型，再从同一版 $W_{t+1}$ 开始下一步。下个 epoch 重新洗牌。若数据流提前耗尽，应让全组在同一边界停步，或让已耗尽输入的 rank 以零贡献继续参加约定的同步。

### 微批累积与有效 token 归一化

若每卡每个微批含 $b$ 条样本，$P$ 张卡各累积 $K$ 个满微批后更新，一步就处理 $PKb$ 次样本访问。窗口内权重固定，可以先累积本地梯度，在更新前统一归约。

语言模型通常对每个有效监督 token 等权。扣除填充和未监督位置后，两卡处理的有效 token 数可能不同。[图 7-4](data-parallel.md#fig-7-4) 沿用 §1.2 的四个微批，跟踪同一个参数坐标。

<span id="fig-7-4"></span>

[![跨微批的有效 token 与梯度和](../figures/dp-token-window.svg)](../figures/dp-token-window.svg)

*图 7-4　先沿每一行合计本卡的 token 数和梯度和，再跨两卡归一化。空微批对这两项都贡献零。*

仍只看参数坐标 $j$。记 $n^{(r)}$ 为 rank $r$ 在这个窗口内的有效 token 数，$G^{(r)}_j$ 为这些 token 对 $w_j$ 的梯度之和。

$$
\begin{aligned}
T &= \sum_r n^{(r)} = 3+5 = 8 \\
g_j &= \frac{\sum_r G^{(r)}_j}{T}
     = \frac{5+10}{8} = 1.875
\end{aligned}\tag{7-2}
$$

rank 0 贡献了 8 个有效 token 中的 3 个，它的本地均值应占 $3/8$。若把两卡的均值直接平均，它就占了 $1/2$。可以先对本地损失和反传，等窗口结束再缩放梯度。若归约返回总和，乘 $1/T$ 即可。若归约已除以卡数 $P$，则乘 $P/T$。归一化后再裁剪、更新。全组的有效 token 数为零时，各卡一起跳过更新。[§1.2 两 rank、两 microbatch 的全局 token mean](foundations.md#两-rank两-microbatch-的全局-token-mean)

### DDP 完整副本的常驻显存

70 亿（7B）个参数以 BF16 保存，每个占 2 B，一份计算权重共 14 GB（十进制）。训练还要保存梯度和跨步使用的更新状态。沿用[图 7-2](data-parallel.md#fig-7-2) 的四个坐标，把权重排成 $2\times2$ 矩阵。在本例的混合精度 Adam 配置中，前向和反向读取 BF16 计算权重 $W$，优化器更新 FP32 主权重 $W^*$。

为什么要多留一份主权重？假设某个权重从 1 开始，每步减去 0.001。第一步算出的 0.999 按最近值写回 BF16，仍是 1。下一步若从这个 1 继续减，同样的小更新又会被舍去。把更新累积在 FP32 主权重上，第二步就能从约 0.999 继续减到约 0.998。每次更新后，再从主权重生成供计算用的 BF16 副本。

Adam 还按坐标维护两份 FP32 状态。**梯度均值矩阵** $m$ 记录梯度的指数移动平均，**梯度平方均值矩阵** $v$ 记录梯度平方的指数移动平均。[Adam 原论文，算法 1](https://arxiv.org/pdf/1412.6980#page=2)

[图 7-5](data-parallel.md#fig-7-5) 按梯度缓冲和更新状态已分配齐全计算，每张 DDP 卡都存下面五项。每一列的 GB 数等于该项每参数的字节数乘以 $7\times10^9$，再除以 $10^9$。

<span id="fig-7-5"></span>

[![DDP 在两张卡上重复保存同一套模型状态](../figures/dp-replica-bytes.svg)](../figures/dp-replica-bytes.svg)

*图 7-5　上两行按单个参数计字节，末行换算为 7B 模型每卡的 GB 数。*

按对象分开计，BF16 计算权重 14 GB、BF16 梯度 14 GB、FP32 主权重 28 GB，Adam 的 $m$ 和 $v$ 各 28 GB。合计 $14+14+28+28+28=112$ GB/卡。写成参数量 $N$ 的函数，每卡的模型状态预算为

$$
\begin{aligned}
M_{\mathrm{DDP}} &= N(2+2+4+4+4) \\
                 &= 16N
\end{aligned}\tag{7-3}
$$

这个预算随精度和布局而变。DDP 每卡计完整副本，分片时只计本卡应保留的状态。激活、临时拼齐的权重和通信工作区另计，整步峰值取决于哪些对象同时驻留。占用最大的三份 FP32 状态均可按坐标更新，这正是 ZeRO 首先切分它们的原因。[§7.3 分片的运行时开销](data-parallel.md#73-分片的运行时开销)

## 7.2 ZeRO 与 FSDP 的状态切分

把上述矩阵按行展开，前两个坐标记为 A（蓝色），后两个记为 B（绿色）。rank 0 更新 A，rank 1 更新 B。后面三张布局图里，每个实框都代表本卡要保存的一段，虚线空框对应另一张卡负责的半段。左边的竖线标出这一级新切分的状态。[ZeRO 原论文 §4–5](https://arxiv.org/pdf/1910.02054#page=9)

DDP 的分块 AllReduce 可以分成两个阶段。ReduceScatter（RS）把归约结果的 A 交给 rank 0、B 交给 rank 1。AllGather（AG）再把两片收齐。

在第六章的分块 Ring 中，完整梯度为 $S$ 字节，每轮每卡向对端发送 $S/P$ 字节。一个阶段共 $P-1$ 轮，记每卡发送量为 $C$。

$$
\begin{aligned}
C &= (P-1)\frac{S}{P} \\
V_{\mathrm{DDP}} &= C+C = 2C
\end{aligned}\tag{7-4}
$$

以下固定每步一个微批、权重与梯度通信精度相同。梯度 RS 和等大权重的 AG 各发送 $C$ 字节，接收另计。[第六章的 Ring AllReduce 分块推导](communication.md#四张卡用六轮做-allreduce)

### ZeRO-1

ZeRO-1 将 Adam 的三份 FP32 矩阵按相同坐标切分。rank 0 保存 $W^*$、$m$、$v$ 的第一行，负责更新 $w_0$ 和 $w_1$。rank 1 保存这三份矩阵的第二行，负责更新 $w_2$ 和 $w_3$。两卡都保留完整的 BF16 计算权重和本地梯度缓冲。[DeepSpeed 的 ZeRO 阶段说明](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/code-docs/source/zero3.rst)

<span id="fig-7-6"></span>

[![ZeRO-1 两卡常驻布局](../figures/dp-zero1-partition.svg)](../figures/dp-zero1-partition.svg)

*图 7-6　ZeRO-1 只切主权重和两份梯度统计矩阵。图中最下面三行都在坐标 1 与 2 之间切开。*

以坐标 2 为例。两卡都计算这个坐标的梯度，由 rank 1 用归约结果更新 $m_2$ 和 $v_2$，再更新主权重 $w_2^*$。这份主权重转成 BF16 后，才作为新版计算权重供下一步使用。这样，每参数的 4 B 仍在各卡复制，12 B 的更新状态由 $P$ 卡均分。

$$
\begin{aligned}
M_1 &= (2+2)N + 12N/P \\
    &= 4N + 12N/P
\end{aligned}\tag{7-5}
$$

把梯度送到更新者手里，可以先做 AllReduce（AR，$2C$）再取本片，也可以直接做 ReduceScatter（RS，$C$）。两条路径都以一次权重 AllGather（AG，$C$）结束，使每张卡拿到完整的新版计算权重。

$$
\begin{aligned}
V_{1,\mathrm{AR}} &= 2C+C = 3C \\
V_{1,\mathrm{RS}} &= C+C = 2C
\end{aligned}\tag{7-6}
$$

### ZeRO-2

[图 7-6](data-parallel.md#fig-7-6) 和[图 7-7a](data-parallel.md#fig-7-7a) 中，rank 0 都只更新 A，区别在**梯度**这一行。ZeRO-1 为四个坐标都保留本地梯度缓冲，可以等到更新前再做 RS。ZeRO-2 每算齐一桶梯度就可以做 RS。这一桶的归约完成后，rank 0 留下 A 的结果，rank 1 留下 B 的结果，存放完整本地梯度的临时缓冲就可以复用。两者即使都走“梯度 RS → 本片更新 → 权重 AG”这条路，ZeRO-2 在这个例子里也只需为每张卡保留两个坐标的梯度。[Hugging Face 的 ZeRO-2 图解](https://nanotron-ultrascale-playbook.static.hf.space/index.html#:~:text=Adding%20gradient%20partitioning)

<span id="fig-7-7a"></span>

[![ZeRO-2 两卡常驻布局](../figures/dp-zero2-partition.svg)](../figures/dp-zero2-partition.svg)

*图 7-7a　rank 0 的归约梯度只留 0、1，rank 1 只留 2、3，两卡仍各存完整计算权重。*

[图 7-7b](data-parallel.md#fig-7-7b) 至[图 7-7d](data-parallel.md#fig-7-7d) 沿用[图 7-2](data-parallel.md#fig-7-2) 的 SGD 更新。归约并取平均后，rank 0 得到前两项 $[3,4]$，rank 1 得到后两项 $[5,6]$。以下 SGD 图例（含[图 7-8b](data-parallel.md#fig-7-8b)）保留手算小数，忽略浮点舍入。例如，手算的 0.7 写回 BF16 时按最近值舍入为 0.69921875。显存和通信量仍按前面约定的精度计。

<span id="fig-7-7b"></span>

[![共同起点：归约两份本地梯度](../figures/dp-sharded-update.svg)](../figures/dp-sharded-update.svg)

*图 7-7b　两卡的本地梯度按相同坐标相加，平均后的 A 片留在 rank 0，B 片留在 rank 1。*

<span id="fig-7-7c"></span>

[![DDP：先收齐梯度，再更新全部坐标](../figures/dp-ddp-gather-gradients.svg)](../figures/dp-ddp-gather-gradients.svg)

*图 7-7c　DDP 的 AllGather 传梯度片，两卡都更新完整权重。*

ZeRO-2 把更新提前到两次通信之间。下图的旧权重一行只画本卡负责更新的片段，两卡前向时都能读取完整权重。

<span id="fig-7-7d"></span>

[![ZeRO-2：先更新本片，再收齐新权重](../figures/dp-zero2-gather-weights.svg)](../figures/dp-zero2-gather-weights.svg)

*图 7-7d　ZeRO-2 各自更新两个坐标，AllGather 传新版计算权重片，拼出下一步使用的完整权重。*

梯度片和计算权重片采用相同精度，两条路径每步的发送量都是 $2C$。ZeRO-2 省下的是每卡的梯度存储，长期保留的部分只有全量的 $1/P$。

$$
\begin{aligned}
M_2 &= 2N + 14N/P \\
V_2 &= C+C = 2C
\end{aligned}\tag{7-7}
$$

### ZeRO-3与FSDP

ZeRO-2 在更新结束时收齐整套模型的权重。ZeRO-3 将计算权重也沿 A、B 切分，更新后每张卡只保留本片。直到某一层即将执行，两卡才交换该层所需的权重。

<span id="fig-7-8a"></span>

[![ZeRO-3 两卡常驻布局](../figures/dp-zero3-partition.svg)](../figures/dp-zero3-partition.svg)

*图 7-8a　ZeRO-3 的常驻布局。rank 0 在五行中都只存前两个坐标，rank 1 在五行中都只存后两个。*

全分片数据并行（FSDP）的切分决定权重平时存在哪里。执行一层时，两张卡先通过 AllGather 交换该层的权重片，各自用拼齐的矩阵算自己的样本。[图 7-8b](data-parallel.md#fig-7-8b) 跟踪一个单元从前向到更新的一步，[图 7-8c](data-parallel.md#fig-7-8c) 则跟踪一条样本怎样在同一张卡上连续通过两层。

<span id="fig-7-8b"></span>

[![一个全分片单元的权重与梯度](../figures/dp-zero3-materialize.svg)](../figures/dp-zero3-materialize.svg)

*图 7-8b　前向和反向 AG 上方，蓝色实线箭头向右传 A，绿色虚线箭头向左传 B。*

沿[图 7-8b](data-parallel.md#fig-7-8b) 数一遍。若前向后释放该单元的完整权重，反向需要再拼一次，随后用一次梯度 RS 把结果交给各片的更新者。全模型各层合计两遍权重 AG 和一遍梯度 RS，每卡共发送 $3C$ 字节。[ZeRO 的通信量推导](https://arxiv.org/pdf/1910.02054#page=14)

$$
\begin{aligned}
M_3 &= (2+2+12)N/P = 16N/P \\
V_3 &= 2C+C = 3C
\end{aligned}\tag{7-8}
$$

**一条样本怎样算完两层？** 取两个线性层，各层分别作为一个分片单元，省略偏置与非线性。两层权重的第一行 $A_0,A_1$ 都归 rank 0，第二行 $B_0,B_1$ 都归 rank 1。[图 7-8c](data-parallel.md#fig-7-8c) 中，rank 0 读样本 $x=[1,1]$。第一层用 AG 收来 $B_0=[3,4]$，接在本地的 $A_0=[1,2]$ 下方。矩阵的两行齐了，rank 0 就能在本卡算出 $h=xW_0=1\cdot [1,2]+1\cdot [3,4]=[4,6]$。

<span id="fig-7-8c"></span>

[![两层前向中的权重交换与本地激活](../figures/dp-two-layer-forward.svg)](../figures/dp-two-layer-forward.svg)

*图 7-8c　蓝、绿箭头交换该层的权重片。沿同一列读黄色框，就是一条样本的输入、中间激活和输出。*

第一层前向结束，rank 0 释放临时拼齐的 $W_0$，留下原来的权重片和本地激活 $h$。第二次 AG 拼齐 $W_1$ 后，rank 0 用这份 $h$ 算出 $y=hW_1=4\cdot [2,1]+6\cdot [1,0]=[14,4]$。rank 1 同时用相同的两套完整权重处理另一条样本，两次 AG 都只交换权重。样本和激活沿各自所在的卡传到下一层。

### 三级切分的显存与通信代价

[图 7-9](data-parallel.md#fig-7-9) 沿用式（7-3）的预算口径，梯度缓冲和优化器状态均已按各自布局分配齐全。取 70 亿个参数、8 卡均分，BF16 计算权重和梯度各占 14 GB，每个 Ring 阶段每卡发送 $C=7\times14/8=12.25$ GB。

<span id="fig-7-9"></span>

[![DDP 与 ZeRO 的每卡显存及通信量](../figures/dp-state-ownership.svg)](../figures/dp-state-ownership.svg)

*图 7-9　左侧条长为每卡理想常驻状态，右侧为每步每卡发送量。全分片行按前向后释放完整权重计算。*

从 ZeRO-1 的梯度 RS 路径切到 ZeRO-2，每卡常驻量从 38.5 降至 26.25 GB，每步仍发送 24.5 GB。若改用 FP32 累积或调整通信精度，需要分别重算常驻梯度与实际传输的字节。

### 跨分片梯度裁剪与一致跳步

使用 FP16 损失缩放时，同一累积窗口里的各卡共用一个缩放因子。窗口结束、梯度完成归约和归一化后，各卡把本片梯度除以缩放因子，恢复原始尺度，再检查有无无穷大或 NaN，并在组内汇总检查结果。只要一片溢出，全组就跳过本次参数和优化器状态更新，并一致调整缩放因子。只有所有分片都有限，才求全局范数、裁剪梯度，再执行更新。[混合精度训练中的梯度裁剪](https://docs.pytorch.org/docs/2.11/notes/amp_examples.html#gradient-clipping)

前例中 `[3,4]` 和 `[5,6]` 的平方和分别是 25 和 61。[图 7-10](data-parallel.md#fig-7-10) 另取两片已经反缩放的梯度 `[3,0]` 和 `[4,0]`。若损失放大了 8 倍，反缩放前看到的是 `[24,0]` 和 `[32,0]`，范数为 40。若先把 40 裁到 2.5 再除以 8，最终范数只有 0.3125。

<span id="fig-7-10"></span>

[![由分片平方和得到共同的裁剪系数](../figures/dp-shard-clipping.svg)](../figures/dp-shard-clipping.svg)

*图 7-10　反缩放后范数为 5，裁剪系数为 0.5。*

记 $s^{(r)}$ 为 rank $r$ 持有的已归一化、处于原始尺度的梯度片。每个参数坐标只计一次，合并各片的平方和，得到 $h=\sqrt{9+16}=5$。两卡都将本片乘以 $2.5/5=0.5$。对任意正阈值 $c$，有

$$
\begin{aligned}
h &= \sqrt{\sum_r \|s^{(r)}\|_2^2} \\
\tilde{s}^{(r)} &= s^{(r)}\min(1,c/h) \qquad (h>0)
\end{aligned}\tag{7-9}
$$

$h=0$ 时保持零梯度。反缩放恢复梯度的尺度，低精度通信已经引入的舍入误差仍会保留。

### 混合分片

跨机拼回权重会占用网络链路。若每台主机都能存下一套分片，可以只在机内切分，两台主机各保留 A、B，这就是**混合分片**。[图 7-11](data-parallel.md#fig-7-11) 中，前向沿横向在本机收齐权重。反向先在本机做 RS，rank 0 和 rank 2 各得到本机两卡对 A 的梯度和。再沿纵向把这两段相加，两边就都有了四卡对 A 的总贡献。B 在另一列独立完成同样的归约。

<span id="fig-7-11"></span>

[![两机四卡的分片组和复制组](../figures/dp-hybrid-groups.svg)](../figures/dp-hybrid-groups.svg)

*图 7-11　横向是每台主机的分片组，纵向是同一参数片的跨机复制组。*

因此，每卡的常驻状态按机内两卡均分，梯度平均的分母却取决于四份输入。四卡输入等权、两级归约都用 SUM 时，最终要除以 4。求裁剪系数时，一台主机上的 A、B 已覆盖全部坐标，在机内合计平方和即可，另一台会得到相同结果。

### CPU 与 NVMe 卸载

若 GPU 放不下本片的更新状态，可以将主权重、梯度均值矩阵和梯度平方均值矩阵的本地分片放入主存，由 CPU 执行 Adam 更新。本机各 rank 共负责 $n$ 个坐标时，三份 FP32 状态需要 $12n$ 字节主存，梯度和传输缓冲另计。

<span id="fig-7-12"></span>

[![CPU 更新与 NVMe 暂存路径](../figures/dp-offload-path.svg)](../figures/dp-offload-path.svg)

*图 7-12　上行沿 PCIe 搬出已归约的梯度，下行取回新版计算权重。采用 NVMe 时还需经过主存暂存。*

计算权重也可卸载。使用某层之前，需要先把本地参数片搬回 GPU，再在组内拼齐。预取能隐藏的时间取决于读取到首次使用之间有多少独立计算。[ZeRO-Offload](https://www.deepspeed.ai/tutorials/zero-offload/) · [ZeRO-Infinity](https://arxiv.org/abs/2104.07857)

## 7.3 分片的运行时开销

上面的 14 GB 只统计全分片的常驻状态。要判断整步能否放进显存，还需沿初始化、前向、反向和更新检查同一时刻存活的缓冲。

### 分片初始化与首步显存峰值

若各卡先建完整模型再切分，初始化时就要容纳全部权重。延迟物化可先记录形状和类型（例如用 meta device），确定本卡范围后再分配存储。分片检查点也可以按相同坐标直接加载。

<span id="fig-7-13"></span>

[![先构建全量权重与直接加载本地分片](../figures/dp-sharded-initialization.svg)](../figures/dp-sharded-initialization.svg)

*图 7-13　同一目标布局的两种初始化路径。rank 0 最终持 A、rank 1 持 B，上方路径曾在每张卡上同时建出 A 和 B。*

同一坐标的副本应有相同初值。首次反向可能创建整层临时梯度和通信桶，若优化器延迟分配状态，两份梯度统计矩阵的存储会在首次更新时出现。应分别在初始化、第一次反向和第一次更新时观测显存峰值。

### 前向释放权重后的反向拼回

[图 7-8b](data-parallel.md#fig-7-8b) 中前向已释放完整权重，反向仍要拼回。这取决于线性层 $Y=XW$ 接到上游梯度 $dY$ 时需要哪些输入。

$$
\begin{aligned}
dW &= X^{\mathsf T}dY \\
dX &= dY\,W^{\mathsf T}
\end{aligned}\tag{7-10}
$$

式（7-10）中，计算 $dW$ 用的是前向保存的 $X$，把梯度传给上一层所需的 $dX$ 却要读取 $W$。若相邻两层 0、1 均需求 $dX$，前向按 0、1 拼两次，反向再按 1、0 拼两次。若让最后一层的完整 $W_1$ 保留到反向，它可以直接复用，一步的 AG 就从四次减到三次。单元的分组也会影响单次分配。把相邻几层一起拼回，消息次数少了，单次需要的完整缓冲也更大。

### 预取（Prefetch）

预取是在当前单元计算时，提前发起下一单元的权重 AllGather。[图 7-14](data-parallel.md#fig-7-14) 中，前向 F0 与 AG1 重叠，反向 B1 与 AG0 也重叠。只要传输先于消费者完成，下一个单元就能直接开算。[Hugging Face 对 FSDP 预取的讲解](https://nanotron-ultrascale-playbook.static.hf.space/index.html#:~:text=With%20prefetching)

<span id="fig-7-14"></span>

[![分片计算顺序与权重驻留](../figures/dp-fsdp-timeline.svg)](../figures/dp-fsdp-timeline.svg)

*图 7-14　两个虚线框分别标出前向 F0 与 AG1、反向 B1 与 AG0 重叠的时段。两处权重占用都是 3 GiB。*

设两个单元的完整权重各占 1 GiB，每卡常驻两片，共 1 GiB。虚线框中，计算正在读一块完整权重，AG 又为另一块分配了独立的接收缓冲。两处都是 $1+1+1=3\ \mathrm{GiB}$。

若只等 F0 释放完整权重后再发起 AG1，前向权重峰值降为 2 GiB，B1 与 AG0 的重叠仍使整步权重峰值达到 3 GiB。若反向也等 B1 释放完整权重后再发起 AG0，任一时刻最多只有一块完整缓冲，整步权重峰值才降为 2 GiB，代价是计算要等待传输。这里仅统计权重，实际显存峰值还要计入同时存活的激活、梯度和工作区。

### 梯度分桶与更新前的等待

梯度桶把多个参数张量的梯度合在一次通信里。[图 7-15](data-parallel.md#fig-7-15) 另取四个大小相同的独立参数张量 $W_0,W_1,W_2,W_3$。反向中，$W_3,W_2$ 的完整梯度分别在 1、3 ms 就绪，组成桶 1。$W_1,W_0$ 的完整梯度分别在 5、6 ms 就绪，组成桶 2。每个桶要等其中最后一个张量的梯度就绪才能发起归约。假设各卡就绪时刻相同、两桶共享一条链路，每个小桶传 2 ms，忽略启动成本和资源竞争。

<span id="fig-7-15"></span>

[![桶就绪、归约与更新等待](../figures/dp-bucket-overlap.svg)](../figures/dp-bucket-overlap.svg)

*图 7-15　每个小桶包含两个完整参数张量的梯度。桶 1 在 3 ms 就绪并开始归约，桶 2 在 6 ms 就绪。*

从反向结束的 6 ms 量到最后一次归约完成，大桶留下 4 ms 等待，小桶留下 2 ms。把桶继续拆小，会增加通信启动次数。各卡要按相同顺序发桶，更新所需的最后一桶归约完成、结果可读时，优化器才可开始。[第六章的通信与等待](communication.md#在时间线上量通信暴露) · [Boehm 对反向计算与梯度同步重叠的图解](https://siboehm.com/articles/22/data-parallel-training)

多个微批可以逐批 RS 并累加本片结果，也可以在末批才归约，后者可能延长完整梯度的驻留。某个参数即使只在早期微批使用，也要保留已写入的贡献直到本步更新。[第 22 章的双进程微批累积算例](optimization.md#问一个-dp-rank-有图另一个没图为什么-overlap-可能失效)

### 本章小结

DP 让不同样本同时计算，再将梯度合并成一次更新。ZeRO 按同一组参数坐标依次分摊更新状态、梯度和权重。全分片每卡只常驻全量状态的 $1/P$，运行时的峰值和耗时还取决于完整权重何时拼回、梯度桶何时归约完毕。

各卡依然独立执行本地样本的整层计算。一条长度 32,768、宽度 4,096 的序列，仅一份 BF16 残差就占 $32768\times4096\times2=256\ \mathrm{MiB}$。若要继续分担这部分激活或一层的矩阵乘，多张卡就要共同处理同一份输入，由此进入第八章的模型切分。[第八章的两卡矩阵乘](model-parallel.md#两张卡手算-columnrow)
