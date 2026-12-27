# T9 · CUDA 二元算子的广播梯度归约

在 [InfiniTrain #287 的 T9](https://github.com/InfiniTensor/InfiniTrain/issues/287#issuecomment-7480502261)
中，以 `4503ea0e8cb8a1687bfb58a0856a06d361f4e411` 为基线。
对至少 100 万个输出元素、基线抽查正确的广播形状，Add 反向传播的逐形状加速比中位数为
**FP32 1.95×（17 组）和 BF16 3.23×（16 组）**。基线没有接通 FP16 二元运算。
[完整数据](t9_binary_backward.csv)包含 25 种形状 × 3 种精度的计时、路径及强制选路结果。

## 改动与适用范围

- `infini_train/src/autograd/elementwise.cc` 根据右对齐的输入维度与输出梯度维度标记实际扩展的轴。
  `infini_train/src/kernels/common/elementwise.h` 定义传给 CUDA 的两个布尔标记。
  例如 `[1,3,7] × [3,7]` 只补齐前导 1，两侧均无需归约。
  Add、Sub、Mul、Div 共用此逻辑。公开 API、CPU 和外部后端的调用签名保持不变。
- `infini_train/src/kernels/cuda/elementwise.cu` 保留 B 向 A 单向广播的约束。
  A 的梯度直接写入，只有使用原子加的 B 目标需要清零。一个 warp 内的有效线程
  若都写同一个位置，先用 CUB 求和，再执行一次原子加。用一次 warp 投票代替逐个检查 32 个偏移。
- FP16、BF16 的原子路径改用 K 个 FP32 临时元素累加，再转回目标精度。
  两遍直方图的第一遍采用跨网格循环，工作区从
  `ceil(N/256) × K` 个 float 限制为 `min(ceil(N/256), 4 × SM数) × K` 个 float。
  第二遍逐列求和。分配、清零、启动和释放都在同一 CUDA stream 上。
- 补齐共享二元前向和算术反向的 FP16 分派，共用前向入口的比较和逻辑算子也能进入 FP16 分支。
  FP16 除法的分母平方在 FP32 中计算，防止 `256²` 溢出导致可表示的梯度变成零。
  新增检查会拒绝秩超出输出的输入、零元素的 B 和不匹配的反向广播维度。
  这些无效输入此前可能越界、除零或给出错误结果。未引入新错误码。
- `tests/autograd/test_autograd_elementwise_backward.cc` 增加数值回归。
  根 `CMakeLists.txt` 注册按需构建的 `tools/benchmark_binary_backward.cc`。

## 单卡实验

CUDA 运行于 WSL2 Ubuntu 24.04，NVIDIA GeForce RTX 4060 Laptop GPU（8 GiB，SM 89），
驱动 616.56，NVCC 和 CUDA runtime 12.8，GCC 13.3，CMake 3.28.3，Release，NCCL 关闭。
InfiniNet 账号可选资源池均为海光 DCU。平台侧使用单卡 BW（gfx936）、HIP 6.3.26093、
PyTorch 2.9.0 做独立交叉验证和内核测试。下表时间全部来自 NVIDIA CUDA Event。

| A × B | FP32 原版 → 新版（μs） | BF16 原版 → 新版（μs） | FP16 新版（μs） |
| --- | ---: | ---: | ---: |
| [2,4,32] × 同形 | 8.567 → 8.499 | 8.806 → 8.943 | 8.021 |
| [2,4,32] × [32] | 19.081 → 13.039 | 26.351 → 13.790 | 13.824 |
| [2,4,32] × [2,4,1] | 20.275 → 12.732 | 22.665 → 19.183 | 18.295 |
| [8,128,1024] × [1024] | 92.058 → 51.302 | 114.142 → 54.989 | 50.244 |
| [8,128,1024] × [128,1024] | 96.905 → 51.985 | 195.550 → 58.197 | 55.535 |
| [8,128,1024] × [8,1,1024] | 96.529 → 51.644 | 739.089 → 56.832 | 54.272 |
| [8,128,1024] × [8,128,1] | 227.567 → 54.238 | 169.847 → 59.767 | 57.412 |
| [64,768,1024] × [1024] | 6255.275 → 2971.648 | 9669.974 → 2938.880 | 2654.208 |
| [64,256,4096] × [256,4096] | 8472.576 → 4343.467 | 13359.104 → 4393.643 | 4096.000 |
| [64,256,4096] × [64,1,4096] | 8525.142 → 4309.333 | 13543.083 → 4281.685 | 4224.341 |
| [64,256,4096] × [64,256,1] | 17310.721 → 4716.885 | 12759.723 → 4631.552 | 4441.429 |

基准在同一 stream 上记录事件，计时区间覆盖 `Add::Backward` 的两侧梯度分配和所有设备操作。
每组预热 5 次，取 9 批的每次平均耗时中位数。每批运行 30 次，超过 2²⁴ 元素时运行 3 次。
原版和新版交替运行 5 轮，再取各形状的中位数。强制选路各测 3 轮。
输入和前向在计时前构造，梯度抽查与路径日志在计时区间外完成。单独的原版路径记录仅加入打印。
小张量时间受主机提交和 WSL 调度影响。唯一变慢的中位数是 BF16 同形 256 元素，
增加 0.137 μs（约 1.6%），两版都命中向量化路径。

### 默认路径的依据

令 N 为输出元素数，K 为 B 元素数。无广播且连续时按对齐情况选向量或标量直接写。
发生广播时，只有 B 末维大于 1 才考虑两遍直方图，其他情况用 warp 原子归约。

- FP32 在 K ≤ 1024、N ≥ 2²⁰、N/K ≥ 4096 时使用两遍直方图。
  对 `[128,128,64] × [64]`，强制原子归约与直方图分别为 94.242 和 55.057 μs。
  对 `[8,128,1024] × [8,1,1024]`，两者分别为 52.770 和 77.107 μs。
  高冲突时减少全局原子操作有利，冲突少时第二遍的成本可能超过收益。
- FP16 和 BF16 保留 K ≤ 4096 的保守分界。BF16 在 K 为 4095、4096、4097 时，
  强制直方图分别为 54.784、53.009、53.897 μs，原子路径为 55.569、56.695、58.675 μs。
  4097 时直方图仍稍快，K 为 8192 时则从 111.957 增至 152.439 μs。
  本矩阵不能确定精确交叉点。设备、时钟和工作负载变化后需要重测。
- CSV 的 `warp_atomic_us` 和 `two_pass_hist_us` 仅在实际命中对应路径时填值。
  `speedup` 为原版时间除以新版时间。BF16 的 `[512,8192] × [8192]` 在 5 次原版
  测量中首个 B 梯度均为 256，期望 512。新版为 512，此行保留计时并从加速统计中排除。

## 正确性

- 单卡 CUDA 的 10 个 CTest 套件全部通过。CPU 的 313 项中 293 项通过、20 项跳过、0 项失败。
  原版 CPU 跳过 18 项，新增两个仅在 CUDA 运行的用例为 FP16 大分母和长归约。
  6 个定向 CUDA 测试在自动、强制原子、强制直方图模式下均通过。
  Compute Sanitizer 的 memcheck 和 synccheck 各跑这 6 个测试，均为 0 错误。
- 数值测试对 Add、Sub、Mul、Div 检查输出及两侧梯度，使用非均匀输入和上游梯度，
  覆盖同形、补前导 1、前导广播、中间广播、末尾广播和单元素广播。
  小用例 FP32、FP16、BF16 绝对容差依次为 1e-5、2e-3、2e-2。
  长归约使用可精确表示的二进制分数，绝对容差 1e-5。浮点归约顺序可能变化，不保证逐位一致。
- InfiniNet 首次作业用 DCU 上的 PyTorch autograd 复算 CUDA 导出的 90 组结果，
  共比较 26,820,411 个值，无超差。最大绝对误差分别为 FP32 2.98e-8、
  FP16 2.44e-4 和 BF16 0。最终构建导出数据的 SHA-256 与平台输入一致。
- 第二次作业用 HIP 包装并编译源码中的两遍直方图设备函数，FP32 四算子 × 7 种形状，
  两侧梯度共 31,657,408 个值，与 DCU PyTorch 参考最大绝对误差为 0。
  hipcc 对第一遍的 void 内核给出返回语句警告，编译和运行成功。此项覆盖提取的内核，
  完整框架的 CUDA 分派、内存管理和性能均由 NVIDIA 实验验证。
- 未覆盖双向广播、非连续视图、多卡、比较和逻辑算子的 FP16 专项数值及其他 NVIDIA 架构。
  性能结论限于 Add 反向，其他三个算子验证数值。

## 复现

在已初始化子模块的两个独立源码目录中运行。原版保留对应提交的全部生产代码，
仅复制基准程序和根 CMake 中的基准目标。实测为加快编译，在两份实验副本中均将
`infini_train_cuda_kernels` 的固定架构列表改为 `89`，提交的构建配置保留原有架构。

```bash
git -c 'url.https://github.com/.insteadOf=git@github.com:' submodule update --init --recursive
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=ON -DUSE_NCCL=OFF -DBUILD_TEST=ON \
  -DCMAKE_CUDA_STANDARD=20 -DCMAKE_CXX_SCAN_FOR_MODULES=OFF
cmake --build build-cuda --target benchmark_binary_backward tests/all -j 3
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
ctest --test-dir build-cuda -L cpu -j 3 --output-on-failure
ctest --test-dir build-cuda -L cuda --output-on-failure
bench=build-cuda/benchmark_binary_backward
"$bench" > pair.csv
# 以下命令在新版运行
"$bench" fp16 > fp16.csv
for dt in fp32 fp16 bf16; do
  "$bench" "$dt" --trace 2> "$dt.trace"
  for mode in atomic hist; do
    INFINITRAIN_BINARY_REDUCTION=$mode "$bench" "$dt" > "$mode-$dt.csv"
  done
done
filter='*BinaryBroadcast*:*MulBroadcast*:*HalfDivBackward*'
for tool in memcheck synccheck; do
  compute-sanitizer --tool "$tool" --error-exitcode 41 \
    build-cuda/tests/autograd/test_autograd_cuda --gtest_filter="$filter"
done
```

一般程序可设置 `INFINITRAIN_LOG_BINARY_BACKWARD=1` 打印路径和两侧广播标记。
强制直方图只对末维变化且 K ≤ 8192 的广播生效，以限制共享内存用量。
环境变量在首次选路时读取，切换模式应分别启动进程。
