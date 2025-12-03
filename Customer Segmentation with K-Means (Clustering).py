from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


class CustomerSegmenter:
    def __init__(self, n_clusters=5):
        self.kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)

    def segment_customers(self, data):
        # 'data' should be scaled (StandardScaler)
        clusters = self.kmeans.fit_predict(data)
        return clusters

    def get_cluster_centers(self):
        return self.kmeans.cluster_centers_