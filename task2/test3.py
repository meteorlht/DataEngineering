import os
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql.functions import col, when, count
# !pip install pyspark
# step：表示时间单位，1 步等于 1 小时。
# type：在线交易类型
# amount：交易金额
# nameOrig：发起交易的客户
# oldbalanceOrg：交易前的余额
# newbalanceOrig：交易后的余额
# nameDest：交易的接收方
# oldbalanceDest：交易前收款人的初始余额
# newbalanceDest：交易后收款人的新余额
# isFraud：欺诈交易（标签字段）
#%%
# 第2步：初始化sparksession
spark = SparkSession.builder \
    .appName("Online Payments Fraud Detection") \
    .config("spark.driver.memory", "8g") \
    .config("spark.executor.memory", "8g") \
    .getOrCreate()
#%%
# 第3步：读取数据
data_path = "PS_20174392719_1491204439457_log.csv"
df = pd.read_csv(data_path)
df = spark.read.csv(data_path, header=True, inferSchema=True)
# print("Schema Dataset:")
# df.printSchema()
#数据展示
print(f'{df.show()}')
#%%
#数据大小
print(f'数据量为{df.count()}条')
#%%
print("数据描述:")
df.describe().show()
#%%
# 使用dropna()删除包含缺失值的行
df_dropped = df.dropna()
df_dropped.show()
#%%
# Analisis distribusi kelas target (isFraud)
print("\nDistribusi Label Fraud:")
df.groupBy("isFraud").count().orderBy("isFraud").show()
#%%
# Menghitung persentase fraud
fraud_percentage = df.filter(col("isFraud") == 1).count() / df.count() * 100
print(f"\nPersentase transaksi fraud: {fraud_percentage:.2f}%")

#%%
# 特征转换
categorical_columns = ["type"]
indexers = [StringIndexer(inputCol=column, outputCol=column+"_index").fit(df) for column in categorical_columns]
# 新增属性，差额
df = df.withColumn("balanceDiff", col("newbalanceOrig") - col("oldbalanceOrg"))
df = df.withColumn("destBalanceDiff", col("newbalanceDest") - col("oldbalanceDest"))
# 特征选择
feature_columns = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", 
                  "oldbalanceDest", "newbalanceDest", "balanceDiff", "destBalanceDiff", "type_index"]
# 合成向量列
assembler = VectorAssembler(inputCols=feature_columns, outputCol="features_unscaled")
#标准化
scaler = StandardScaler(inputCol="features_unscaled", outputCol="features", withStd=True, withMean=True)
# 分割数据集为训练集与测试集
(train_data, test_data) = df.randomSplit([0.8, 0.2], seed=42)
print(f"\n训练集数量: {train_data.count()}")
print(f"测试集数量: {test_data.count()}")
#%%
from pyspark.sql import functions as F
null_counts = df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).show()

#%%
# 训练训练与验证模型
def train_and_evaluate_model(classifier, model_name):
    # Buat pipeline
    pipeline = Pipeline(stages=indexers + [assembler, scaler, classifier])
    # 训练模型
    model = pipeline.fit(train_data)
    # 预测数据
    predictions = model.transform(test_data)
    # 验证模型
    binary_evaluator = BinaryClassificationEvaluator(labelCol="isFraud")
    auc = binary_evaluator.evaluate(predictions)
    
    multi_evaluator = MulticlassClassificationEvaluator(labelCol="isFraud", metricName="accuracy")
    accuracy = multi_evaluator.evaluate(predictions)
    
    multi_evaluator = MulticlassClassificationEvaluator(labelCol="isFraud", metricName="f1")
    f1 = multi_evaluator.evaluate(predictions)
    
    print(f"\n--- 使用 {model_name} 模型---")
    print(f"AUC: {auc:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    return model, predictions, auc, accuracy, f1
#%%
#设置超参数，使用LOGISTIC REGRESSION、RANDOM FOREST、GRADIENT BOOSTED TREES三种模型进行预测分类。
# 1. LOGISTIC REGRESSION
lr = LogisticRegression(labelCol="isFraud", featuresCol="features", maxIter=10, regParam=0.1)
lr_model, lr_predictions, lr_auc, lr_accuracy, lr_f1 = train_and_evaluate_model(lr, "Logistic Regression")
# 2. RANDOM FOREST 
rf = RandomForestClassifier(labelCol="isFraud", featuresCol="features", numTrees=100)
rf_model, rf_predictions, rf_auc, rf_accuracy, rf_f1 = train_and_evaluate_model(rf, "Random Forest")
# 3. GRADIENT BOOSTED TREES
gbt = GBTClassifier(labelCol="isFraud", featuresCol="features", maxIter=10)
gbt_model, gbt_predictions, gbt_auc, gbt_accuracy, gbt_f1 = train_and_evaluate_model(gbt, "Gradient Boosted Trees")
#%%

# 模型性能比较
model_comparison = spark.createDataFrame([
    ("Logistic Regression", lr_auc, lr_accuracy, lr_f1),
    ("Random Forest", rf_auc, rf_accuracy, rf_f1),
    ("Gradient Boosted Trees", gbt_auc, gbt_accuracy, gbt_f1)
], ["Model", "AUC", "Accuracy", "F1 Score"])

print("\n--- 模型性能比较 ---")
model_comparison.show()

#%%
# 选择最优化模型
metrics_df = spark.createDataFrame([
    ("Logistic Regression", lr_auc),
    ("Random Forest", rf_auc),
    ("Gradient Boosted Trees", gbt_auc)], ["Model", "AUC"])
# 得到模型属性
print("\n--- 模型属性 ---")
best_model_info = metrics_df.orderBy(col("AUC").desc()).first()
best_model_name = best_model_info["Model"]
best_auc = best_model_info["AUC"]
# 找出最优化模型
if best_model_name == "Logistic Regression":
    best_model_pipeline = lr_model
    best_predictions = lr_predictions
    best_accuracy = lr_accuracy
    best_f1 = lr_f1
elif best_model_name == "Random Forest":
    best_model_pipeline = rf_model
    best_predictions = rf_predictions
    best_accuracy = rf_accuracy
    best_f1 = rf_f1
else:  # Gradient Boosted Trees
    best_model_pipeline = gbt_model
    best_predictions = gbt_predictions
    best_accuracy = gbt_accuracy
    best_f1 = gbt_f1
print(f"\n--- 模型名称: {best_model_name} ---")
print(f"AUC: {best_auc:.4f}")
print(f"Accuracy: {best_accuracy:.4f}")
print(f"F1 Score: {best_f1:.4f}")
spark.stop()
#%%
# 模型可视化比较
models = ["Logistic Regression", "Random Forest", "Gradient Boosted Trees", f"Best Model ({best_model_name})"]
aucs = [lr_auc, rf_auc, gbt_auc, best_auc]
accuracies = [lr_accuracy, rf_accuracy, gbt_accuracy, best_accuracy]
f1_scores = [lr_f1, rf_f1, gbt_f1, best_f1]

metrics_df = pd.DataFrame({
    'Model': models,
    'AUC': aucs,
    'Accuracy': accuracies,
    'F1 Score': f1_scores
})

#%%
# Plot hasil
fig, ax = plt.subplots(figsize=(12, 6))
ind = np.arange(len(models))
width = 0.25

ax.bar(ind - width, aucs, width, label='AUC')
ax.bar(ind, accuracies, width, label='Accuracy')
ax.bar(ind + width, f1_scores, width, label='F1 Score')

ax.set_ylabel('Score')
ax.set_title('Performance Comparison of Fraud Detection Models')
ax.set_xticks(ind)
ax.set_xticklabels(models, rotation=45, ha='right')
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()
#%%
# Simpan model terbaik
best_model_path = "best_fraud_detection_model"
best_model_pipeline.write().overwrite().save(best_model_path)
print(f"\nModel terbaik ({best_model_name}) telah disimpan di: {best_model_path}")
#%%
# Menutup spark session
spark.stop()