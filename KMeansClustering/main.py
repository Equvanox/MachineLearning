import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

RANDOM_SEED = 42

dataset = pd.read_csv(r"D:\VisualStudioCode\Python\AI\MachineLearning\KMeansClustering\Datasets\Mall_Customers.csv")

# Since it's unsupervised, we don't know labels, we need to create labels or clusters as a goal
X = dataset.iloc[:,3:].values   # just for learning purpose, taking 2 features, easy to visualise 2d plot 
# X = dataset.iloc[:,2:].values

# Finding Optimal number of clusters(Elbow Method - WCSS Method)
wcss = list()
for k in range(1,11):
    kmeans_obj = KMeans(
        n_clusters=k,
        init='k-means++',               # we can choose the centeroid initialization method, kmeans++ or random
        random_state=RANDOM_SEED
        )
    kmeans_obj.fit(X)
    # print(kmeans_obj.inertia_)
    wcss.append(kmeans_obj.inertia_)


# Plotting Elbow Curve
fig = plt.figure(figsize=(7,5))
fig.canvas.manager.set_window_title('Elbow Curve')
plt.plot(range(1,11), wcss, color="blue")
plt.title("WCSS vs K")
plt.xlabel("K")
plt.ylabel("WCSS")
# plt.show()


# Now we can decide optimal k is 5, running kmeans for 5
model = KMeans(
    n_clusters=5, #7,
    init="k-means++",
    random_state=RANDOM_SEED
)
y_means = model.fit_predict(X)
print(model, model.get_params())
print(y_means)


# Visualizing Clusters
fig = plt.figure(figsize=(7,5))
fig.canvas.manager.set_window_title("K-Means Clustering")
plt.scatter(X[y_means == 0, 0], X[y_means == 0, 1], c='r', s=50, label="Cluster A")
plt.scatter(X[y_means == 1, 0], X[y_means == 1, 1], c='b', s=50, label="Cluster B")
plt.scatter(X[y_means == 2, 0], X[y_means == 2, 1], c='c', s=50, label="Cluster C")
plt.scatter(X[y_means == 3, 0], X[y_means == 3, 1], c='y', s=50, label="Cluster D")
plt.scatter(X[y_means == 4, 0], X[y_means == 4, 1], c='g', s=50, label="Cluster E")
print(model.cluster_centers_)
plt.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], c="black", s=75, label="Centeroids")
plt.title("Features=2, K=5")
plt.xlabel("Annual Income(k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()

# ax = fig.add_subplot(111, projection='3d')
# ax.scatter(X[y_means == 0, 0], X[y_means == 0, 1], X[y_means == 0, 2], c='r', s=50, label="Cluster A")
# ax.scatter(X[y_means == 1, 0], X[y_means == 1, 1], X[y_means == 1, 2], c='b', s=50, label="Cluster B")
# ax.scatter(X[y_means == 2, 0], X[y_means == 2, 1], X[y_means == 2, 2], c='c', s=50, label="Cluster C")
# ax.scatter(X[y_means == 3, 0], X[y_means == 3, 1], X[y_means == 3, 2], c='y', s=50, label="Cluster D")
# ax.scatter(X[y_means == 4, 0], X[y_means == 4, 1], X[y_means == 4, 2], c='g', s=50, label="Cluster E")
# ax.scatter(X[y_means == 5, 0], X[y_means == 5, 1], X[y_means == 5, 2], c='pink', s=50, label="Cluster F")
# ax.scatter(X[y_means == 6, 0], X[y_means == 6, 1], X[y_means == 6, 2], c='magenta', s=50, label="Cluster G")
# ax.scatter(model.cluster_centers_[:,0], model.cluster_centers_[:,1], model.cluster_centers_[:,2], c="black", s=75, label="Centeroids")
# ax.set_title("Features=3, K=7")
# ax.set_xlabel("Age")
# ax.set_ylabel("Annual Income(k$)")
# ax.set_zlabel("Spending Score (1-100)")
# ax.legend()
plt.show()