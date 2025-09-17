# railway-weel-detection
好的 ✅
我帮你整理一个 **中文的 README 文档**（面向科研/工程人员），并附带一个 **运行说明**。

---

# 🚆 铁路振动数据异常检测管道 README

## 📖 项目简介

本项目实现了一个 **基于机器学习与深度学习的铁路振动数据异常检测管道**。
目标是通过列车加速度计采集的振动信号，提取特征并训练模型，用于识别 **车轮/转向架可能存在的异常状态**。

本项目支持以下三种异常检测方法：

* **Isolation Forest (孤立森林)**
* **One-Class SVM (单类支持向量机)**
* **LSTM 自编码器 (深度学习方法)**

程序会自动比较三种模型的性能，并选择 **召回率（Recall）最高的模型**作为最终检测器。

---

## 📂 文件结构

```
├── dataset/                # 数据目录（需自行准备）
│   ├── X.npy               # 振动信号数组 (n_samples, n_timesteps)
│   ├── y.npy               # 标签数组 (n_samples,)
├── results/                # 运行结果保存目录
│   ├── log.txt             # 日志文件
│   ├── *_model.pkl / .h5   # 训练好的模型
│   ├── feature_scaler.pkl  # 特征标准化器
├── figures/                # 可视化结果保存目录
│   ├── signal_samples.png
│   ├── feature_distributions.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── pr_curves.png
│   ├── decision_scores.png
├── main.py                 # 主程序（即你给我的代码）
└── README.md               # 项目说明文档
```

---

## ⚙️ 数据说明
dataset地址：https://www.kaggle.com/datasets/tamaryovell/predictive-maintanace-train-bogie-vibrations
* **X.npy**：二维数组，存储振动信号，形状为 `(样本数, 时间点数)`
* **y.npy**：一维数组，存储标签，可以是连续值（健康评分），程序会自动转化为二分类标签（0=正常，1=异常）。

标签转化方式：

> 以 **`y` 的中位数作为阈值**，高于阈值的样本判定为异常 (1)，否则为正常 (0)。

---

## 📊 特征提取

程序会从每个振动窗口中提取 **35 维特征**，包括：

* **时域特征**：均值、标准差、峰值、能量、偏度、峰度等
* **频域特征**：功率谱密度、主频、频带能量、谱熵、谱质心等
* **统计/导数特征**：差分均值、差分方差、最大导数、正导数比例等

---

## 🤖 模型训练与评估

支持三种方法：

1. **Isolation Forest**：基于树的无监督方法
2. **One-Class SVM**：基于核方法的异常检测
3. **LSTM Autoencoder**：基于时间序列的重构误差

评估指标包括：

* **准确率 (Accuracy)**
* **精确率 (Precision)**
* **召回率 (Recall)**
* **F1 值**
* **混淆矩阵**
* **ROC 曲线 & AUC**
* **PR 曲线 & AUC**

---

## 📈 可视化结果

程序会自动保存以下图表：

1. **原始信号样例**（正常 vs 异常）
2. **特征分布对比**
3. **训练集 & 测试集混淆矩阵**
4. **ROC 曲线**
5. **PR 曲线**
6. **决策分数分布（正常/异常）**

---

## 🚀 使用方法

### 1️⃣ 安装依赖

```bash
pip install numpy matplotlib seaborn scikit-learn tensorflow joblib
```

### 2️⃣ 准备数据

在 `dataset/` 文件夹下放置：

* `X.npy`
* `y.npy`

### 3️⃣ 运行程序

```bash
python main.py
```

运行结束后，日志会保存到 `results/log.txt`，训练好的模型会保存到 `results/`，可视化结果会保存到 `figures/`。

---

## 📌 注意事项

* 数据量较大时，**特征提取**可能较慢（建议分批处理或并行优化）。
* Autoencoder 模型默认训练 **100 轮**，如需加速可调小 `epochs`。
* 如果需要使用 **单一模型**，可在 `train_anomaly_detection_model()` 调用时传入 `method='iforest' / 'ocsvm' / 'autoencoder'`。

