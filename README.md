# 🌊 水质异常智能预警系统 (Water Quality Intelligent Warning System)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)

## 📖 项目简介

本项目是一个面向工业/农业数字孪生场景的**端到端机器学习预测系统**。
系统通过分析多维度水质传感器数据（如 pH 值、浊度、溶解氧等），构建基于机器学习的高精度分类模型，实现对水质异常状态的实时预警。项目完整实现了从数据清洗、自动化特征对齐、超参数调优，到模型序列化导出与实时流数据推理的全链路工程脚手架。

## ✨ 核心功能

- **自动化模型流 (Pipeline)：** 集成数据标准化与分类算法（SVM/MLP/XGBoost），有效防止数据泄露。
- **超参数自动寻优：** 引入 `RandomizedSearchCV` 在大规模参数空间中高效锁定最佳模型配置。
- **无缝模型部署：** 规范化的模型序列化机制，确保训练端与推理端的特征空间严格一致。
- **实时数字孪生预警：** 模拟 IoT 边缘网关数据流，实现毫秒级异常研判与滚动播报。

## 📁 目录结构

```text
water_quality_warning_system/
├── data/                       # 存放原始传感器数据集 (受 .gitignore 保护，不上传云端)
├── notebooks/                  # Jupyter Notebook 实验记录与数据探索 (EDA) 草稿
├── main.py                     # 核心训练脚本：负责数据加载、流水线训练、调优与模型打包
├── realtime_inference.py       # 边缘计算推理脚本：模拟接收实时传感器数据并输出预警状态
├── requirements.txt            # 项目运行所需的 Python 依赖清单
└── README.md                   # 项目说明文档
```

## 🚀 快速开始

### 1. 环境准备

建议使用 Conda 创建独立的虚拟环境，并安装必要的依赖包：

Bash

```
# 安装核心依赖
pip install -r requirements.txt
```

### 2. 训练预警模型

请确保 `data/` 目录下已放置训练所需的水质数据集（CSV格式），然后执行训练脚本：

Bash

```
python main.py
```

*运行成功后，项目根目录会自动生成 `water_quality_warning_model.pkl` 模型文件。*

### 3. 启动实时监控

无需额外配置数据集，直接运行推理脚本即可模拟数字孪生系统的实时监控大屏：

Bash

```
python realtime_inference.py
```

*控制台将每隔 2 秒输出最新的传感器侦测指标及 AI 研判结果，按 `Ctrl+C` 可安全退出。*

## 🛠️ 技术栈

- **核心语言:** Python
- **数据处理:** Pandas, NumPy, SciPy
- **机器学习:** Scikit-learn (SVM, MLP, Pipeline, RandomizedSearchCV)
- **工程化工具:** Joblib (模型序列化)

## 🔮 未来规划 (Future Work)

- [ ] 接入真实的 MQTT 物联网传感器数据流。
- [ ] 引入时间序列模型 (如 LSTM / Prophet) 进行水质趋势预测。
- [ ] 封装 FastAPI 接口，为前端可视化 Dashboard 提供数据推流。