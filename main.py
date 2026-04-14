import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from scipy.stats import loguniform
import joblib
import time


def load_and_prepare_data(filepath):
    """1. 读取并准备数据 (请替换为你前几周写好的清洗逻辑)"""
    print("正在加载数据...")
    # 假设你的文件叫 water_quality.csv，放在 data 目录下
    df = pd.read_csv(filepath)

    # 【请在这里插入你之前的填补缺失值代码】
    # 例如：df.fillna(df.mean(), inplace=True)
    df = df.fillna(df.mean())

    # 假设最后一列 'Potability' 是我们要预测的标签
    X = df.drop('Potability', axis=1)
    y = df['Potability']

    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_and_export_model(X_train, y_train):
    """2. 训练模型、超参数调优并导出"""
    print("开始构建 SVM 训练流水线...")
    # 将标准化和模型绑定
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(probability=True))
    ])

    # 定义超参数搜索空间
    param_dist = {
        'svm__C': loguniform(1e-2, 1e2),
        'svm__gamma': loguniform(1e-3, 1e1),
        'svm__kernel': ['rbf']
    }

    print("启动自动化参数搜索 (这可能需要一两分钟)...")
    start_time = time.time()
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_dist,
        n_iter=10,  # 为了演示速度先设为10，实际工程可以设大一点
        cv=3,
        scoring='f1_macro',
        n_jobs=-1,
        random_state=42
    )

    random_search.fit(X_train, y_train)
    print(f"训练完成！耗时: {time.time() - start_time:.2f} 秒")
    print(f"找到的最佳参数: {random_search.best_params_}")

    # 3. 提取最好模型并保存
    best_model = random_search.best_estimator_
    joblib.dump(best_model, 'water_quality_warning_model.pkl')
    print("✅ 模型流水线已成功保存为 water_quality_warning_model.pkl")


if __name__ == "__main__":
    # 执行主流程
    # 注意：这里的路径写法 'data/你的文件名.csv'
    X_train, X_test, y_train, y_test = load_and_prepare_data('data/water_potability.csv')
    train_and_export_model(X_train, y_train)