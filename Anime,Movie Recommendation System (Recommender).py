from scipy.sparse.linalg import svds
import pandas as pd
import numpy as np


class RecommenderSystem:
    def __init__(self, ratings_matrix, k=50):
        # ratings_matrix: User vs Item matrix
        self.R = ratings_matrix.to_numpy()
        self.k = k  # Number of latent factors

    def train(self):
        # Singular Value Decomposition
        U, sigma, Vt = svds(self.R, k=self.k)
        sigma = np.diag(sigma)
        # Reconstruct matrix with predictions
        self.predicted_ratings = np.dot(np.dot(U, sigma), Vt)

    def recommend(self, user_id, num_recommendations=5):
        # Get user's predicted ratings and sort them
        user_row_number = user_id - 1
        sorted_indices = np.argsort(self.predicted_ratings[user_row_number])[::-1]
        return sorted_indices[:num_recommendations]