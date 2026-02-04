import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster import hierarchy

RANDOM_SEED = 42

# dataset
dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\HierarchicalClustering\AgglomerativeClustering\Datasets\Mall_Customers.csv")
X = dataset.iloc[:,3:].values

# finding optimum number of clusters
dendrogram = hierarchy.dendrogram(hierarchy.linkage(X,method="ward"))
plt.title("Finding Optimum No of Clusters")
plt.xlabel("Customers")
plt.ylabel("Euclidean Distance")
# plt.show()

# looking at dendrogram, we can tell 3 and 5 are the choices for optimum number of clusters
# model = AgglomerativeClustering(n_clusters=5,linkage="ward")
model = AgglomerativeClustering(n_clusters=3,linkage="ward")
y_pred = model.fit_predict(X)

# visualize
fig = plt.figure(figsize=(7,5))
fig.canvas.manager.set_window_title("Hierarchical Clustering")
plt.scatter(X[y_pred==0,0], X[y_pred==0,1], c="r", s=50, label="Cluster A")
plt.scatter(X[y_pred==1,0], X[y_pred==1,1], c="g", s=50, label="Cluster B")
plt.scatter(X[y_pred==2,0], X[y_pred==2,1], c="b", s=50, label="Cluster C")
# plt.scatter(X[y_pred==3,0], X[y_pred==3,1], c="y", s=50, label="Cluster D")
# plt.scatter(X[y_pred==4,0], X[y_pred==4,1], c="c", s=50, label="Cluster E")
plt.title("Agglomerative Clustering")
plt.xlabel("Annual Income(k$)")
plt.ylabel("Spending Score(1-100)")
plt.legend()
plt.show()