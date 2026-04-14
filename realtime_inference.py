import pandas as pd
import random
import time
import joblib

# 1. 加载预训练的工程管线
try:
    pipeline = joblib.load('water_quality_warning_model.pkl')
    print("预警模型加载成功，开始监听传感器数据流...")
except FileNotFoundError:
    print("未找到模型文件，请先执行训练脚本。")
    exit()


def fetch_sensor_data():
    """模拟生成与 Kaggle 水质数据集完全对应的 9 维特征 DataFrame"""
    # 构造一个带有确切列名的字典，严格对齐训练时的特征
    data = {
        'ph': [random.uniform(6.5, 8.5)],
        'Hardness': [random.uniform(150.0, 250.0)],
        'Solids': [random.uniform(10000.0, 30000.0)],
        'Chloramines': [random.uniform(4.0, 9.0)],
        'Sulfate': [random.uniform(250.0, 400.0)],
        'Conductivity': [random.uniform(300.0, 500.0)],
        'Organic_carbon': [random.uniform(10.0, 20.0)],
        'Trihalomethanes': [random.uniform(50.0, 90.0)],
        'Turbidity': [random.uniform(3.0, 6.0)]
    }
    # 转换为 Pandas DataFrame 格式，消除 UserWarning 警告
    return pd.DataFrame(data)


# 2. 模拟实时监控轮询
while True:
    try:
        # 获取实时数据帧 (现在这是一个包含 9 列的 DataFrame)
        current_data = fetch_sensor_data()

        # 模型推理
        prediction = pipeline.predict(current_data)[0]
        anomaly_prob = pipeline.predict_proba(current_data)[0][1]

        status = "🟢 正常" if prediction == 0 else "🔴 异常告警"

        # 打印部分核心指标用于展示
        ph_val = current_data['ph'].values[0]
        turb_val = current_data['Turbidity'].values[0]

        print(
            f"[{time.strftime('%H:%M:%S')}] 传感器读数: pH={ph_val:.2f}, 浊度={turb_val:.2f} | 状态: {status} (异常概率: {anomaly_prob:.1%})")

        time.sleep(2)

    except KeyboardInterrupt:
        print("\n监控系统已安全退出。")
        break