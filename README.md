# K-Means++ Clustering / K-Means++聚类

[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 简介 / Introduction

这是一个纯C++23实现的K-Means++聚类算法，包含肘部法则（Elbow Method）和轮廓系数（Silhouette Score）评估。K-Means++是K-Means算法的改进版本，通过智能的初始质心选择获得更好的聚类效果。

This is a pure C++23 implementation of the K-Means++ clustering algorithm, including the Elbow Method and Silhouette Score evaluation. K-Means++ is an improved version of the K-Means algorithm that achieves better clustering results through intelligent initial centroid selection.

## 算法原理 / Algorithm Principles

### K-Means++初始化 / K-Means++ Initialization

1. 从数据点中随机选择第一个质心
2. 对于每个数据点 $x$，计算它到已选质心的最小距离 $D(x)$
3. 以概率 $\frac{D(x)^2}{\sum D(x)^2}$ 选择下一个质心
4. 重复步骤2-3直到选择 $k$ 个质心

### K-Means迭代 / K-Means Iteration

1. **分配步骤**：将每个点分配到最近的质心
   ```
   C_i = {x : ||x - μ_i|| ≤ ||x - μ_j||, ∀j}
   ```

2. **更新步骤**：重新计算质心
   ```
   μ_i = (1/|C_i|) * Σ_{x∈C_i} x
   ```

3. 重复直到收敛（质心变化小于阈值）

### 肘部法则 / Elbow Method

通过绘制不同 $k$ 值的惯性（Inertia）曲线，寻找"肘部"点：

```
Inertia = Σ_{i=1}^{k} Σ_{x∈C_i} ||x - μ_i||²
```

### 轮廓系数 / Silhouette Score

对于每个样本 $i$：

```
a(i) = 平均类内距离
b(i) = 平均最近类间距离
s(i) = (b(i) - a(i)) / max(a(i), b(i))
```

轮廓系数范围 $[-1, 1]$，越接近1表示聚类效果越好。

## 特性 / Features

- **纯C++23实现**：使用`std::expected`进行错误处理，`std::ranges`进行数据处理
- **K-Means++初始化**：智能选择初始质心，避免局部最优
- **多次初始化**：支持多次运行选择最佳结果
- **评估指标**：内置肘部法则和轮廓系数
- **特征转换**：支持将数据点转换为到质心的距离向量

## 编译 / Compilation

```bash
# 编译主程序
 g++ -std=c++23 -Wall -Wextra -pedantic -O3 -o kmeans_demo main.cpp

# 编译测试
 g++ -std=c++23 -Wall -Wextra -pedantic -O3 -o test_kmeans test_kmeans.cpp

# Windows MSVC
cl /std:c++23 /W4 /O2 /EHsc main.cpp /Fe:kmeans_demo.exe
```

## 使用示例 / Usage Examples

### 基本用法 / Basic Usage

```cpp
#include "kmeans.hpp"
using namespace kmeans;

// 配置参数
KMeansParams params;
params.k = 3;                    // 聚类数
params.max_iterations = 300;     // 最大迭代次数
params.tolerance = 1e-4;         // 收敛阈值
params.n_init = 10;              // 初始化次数
params.random_seed = 42;         // 随机种子

// 创建模型
KMeansPlusPlus<double> kmeans(params);

// 训练数据
std::vector<Point<double>> data = {
    {1.0, 2.0}, {1.5, 1.8}, {5.0, 8.0},
    {8.0, 8.0}, {1.0, 0.6}, {9.0, 11.0}
};

// 聚类
auto result = kmeans.fit(data);

// 获取标签和质心
const auto& labels = kmeans.labels();
const auto& centroids = kmeans.centroids();

// 预测新数据
std::vector<Point<double>> new_data = {{2.0, 3.0}};
auto predictions = kmeans.predict(new_data);
```

### 运行演示 / Run Demo

```bash
# 基本聚类演示
./kmeans_demo basic

# 肘部法则寻找最优k
./kmeans_demo elbow

# 轮廓系数分析
./kmeans_demo silhouette

# 高维数据聚类
./kmeans_demo highdim
```

## API参考 / API Reference

### KMeansParams

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| k | size_t | 3 | 聚类数 |
| max_iterations | size_t | 300 | 最大迭代次数 |
| tolerance | double | 1e-4 | 收敛阈值 |
| n_init | size_t | 10 | 初始化运行次数 |
| random_seed | std::optional<unsigned int> | nullopt | 随机种子 |

### KMeansPlusPlus

- `fit(data)`: 训练聚类模型
- `predict(data)`: 预测数据点所属聚类
- `transform(data)`: 将数据点转换为到各质心的距离
- `score(data)`: 计算负惯性（越大越好）
- `inertia()`: 获取最佳惯性值
- `labels()`: 获取训练数据的聚类标签
- `centroids()`: 获取质心坐标

### ElbowMethod

```cpp
auto result = ElbowMethod<double>::find_optimal_k(data, min_k, max_k, seed);
// result.optimal_k - 最优k值
// result.inertias - 各k值的惯性列表
```

### SilhouetteScore

```cpp
double score = SilhouetteScore<double>::compute(data, labels, k);
// score范围[-1, 1]，越接近1越好
```

## 测试 / Testing

```bash
./test_kmeans
```

包含13个单元测试，覆盖参数验证、简单聚类、预测、特征转换、肘部法则、轮廓系数等场景。

## 实现细节 / Implementation Details

### 距离计算优化 / Distance Calculation Optimization

使用平方欧氏距离进行质心分配，避免不必要的平方根计算：

```cpp
T squared_distance = Σ (a[i] - b[i])²
```

只在需要实际距离时（如transform）计算平方根。

### 空簇处理 / Empty Cluster Handling

当某个簇没有数据点时，从数据集中随机选择一个点作为新的质心。

## 致谢 / Acknowledgments

- **K-Means++算法**: Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. In *Proceedings of the eighteenth annual ACM-SIAM symposium on Discrete algorithms* (pp. 1027-1035).

- **K-Means算法**: Lloyd, S. (1982). Least squares quantization in PCM. *IEEE transactions on information theory*, 28(2), 129-137.

- **轮廓系数**: Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of computational and applied mathematics*, 20, 53-65.

## 许可证 / License

MIT License - 详见 [LICENSE](LICENSE) 文件
