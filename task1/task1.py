#第一步，导入本地向量Vector和Vectors，导入所需要的类
import pyspark
from pyspark.ml.linalg import Vector,Vectors
from pyspark.shell import spark
from pyspark.sql import Row,functions
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml import Pipeline
from pyspark.ml.feature import IndexToString, StringIndexer, \
VectorIndexer,HashingTF, Tokenizer
from pyspark.ml.classification import LogisticRegression, \
LogisticRegressionModel,BinaryLogisticRegressionSummary, \
LogisticRegression

#第2步，查看数据
def f(x):
    rel = {}
    rel['features']=Vectors. \
    dense(float(x[0]),float(x[1]),float(x[2]),float(x[3]))
    rel['label'] = str(x[4])
    return rel
data = spark.sparkContext. \
    textFile("file:///Users/liuhaitao/PycharmProjects/DataEngineering/task1/iris.txt"). \
    map(lambda line: line.split(',')). \
    map(lambda p: Row(**f(p))). \
    toDF()
data.show()


# 第3步：分别获取标签列和特征列，进行索引并进行重命名。
labelIndexer = StringIndexer().\
    setInputCol("label"). \
    setOutputCol("indexedLabel"). \
    fit(data)
featureIndexer = VectorIndexer(). \
    setInputCol("features"). \
    setOutputCol("indexedFeatures"). \
    fit(data)

# 第4步：设置LogisticRegression算法的参数。这里设置了循环次数为100次，规范化项为0.3等
lr = LogisticRegression(). \
    setLabelCol("indexedLabel"). \
    setFeaturesCol("indexedFeatures"). \
    setMaxIter(100). \
    setRegParam(0.3). \
    setElasticNetParam(0.8)
#打印参数结果
print("LogisticRegression parameters:\n" + lr.explainParams())

# 第5步：设置一个IndexToString的转换器，把预测的类别重新
# 转化成字符型的。构建一个机器学习流水线，设置各
# 个阶段。上一个阶段的输出将是本阶段的输入。
labelConverter = IndexToString(). \
    setInputCol("prediction"). \
    setOutputCol("predictedLabel"). \
    setLabels(labelIndexer.labels)
lrPipeline = Pipeline(). \
    setStages([labelIndexer, featureIndexer, lr, labelConverter])

# 第6步：把数据集随机分成训练集和测试集，其中训练集占
# 70%。Pipeline本质上是一个估计器，当Pipeline调用fit()
# 的时候就产生了一个PipelineModel，它是一个转换器。
# 然后，这个PipelineModel就可以调用transform()来进行
# 预测，生成一个新的DataFrame，即利用训练得到的模型
# 对测试集进行验证。
# 将数据分成训练数据与测试数据
trainingData, testData = data.randomSplit([0.7, 0.3])
# 训练模型
lrPipelineModel = lrPipeline.fit(trainingData)
# 验证集进行验证
lrPredictions = lrPipelineModel.transform(testData)


# 第7步：输出预测的结果，其中，select选择要输出的列，
# collect获取所有行的数据，用foreach把每行打印出来。
preRel = lrPredictions.select( \
    "predictedLabel", \
    "label", \
    "features", \
    "probability"). \
    collect()
for item in preRel:
    print(str(item['label'])+','+ \
    str(item['features'])+'-->prob='+ \
    str(item['probability'])+',predictedLabel'+ \
    str(item['predictedLabel']))



# 第8步：对训练的模型进行评估。创建一个
# MulticlassClassificationEvaluator实例，用setter方法把预
# 测分类的列名和真实分类的列名进行设置，然后计算预测
# 准确率。

evaluator = MulticlassClassificationEvaluator(). \
    setLabelCol("indexedLabel"). \
    setPredictionCol("prediction")
lrAccuracy = evaluator.evaluate(lrPredictions)
print(lrAccuracy)

# 第9步：可以通过model来获取训练得到的逻辑斯蒂模型。
# lrPipelineModel是一个PipelineModel，因此，可以通过调
# 用它的stages方法来获取模型，具体如下：
lrModel = lrPipelineModel.stages[2]
print ("Coefficients: \n " + str(lrModel.coefficientMatrix)+ \
    "\nIntercept: "+str(lrModel.interceptVector)+ \
    "\n numClasses: "+str(lrModel.numClasses)+ \
    "\n numFeatures: "+str(lrModel.numFeatures))