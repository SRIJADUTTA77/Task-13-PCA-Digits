import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ===========================
# STEP 1: Load Dataset
# ===========================
digits = load_digits()
X = digits.data
y = digits.target

print("Original shape:", X.shape)

# ===========================
# STEP 2: Standard Scaling
# ===========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===========================
# STEP 3: Apply PCA with multiple components
# ===========================
components = [2, 10, 30, 50]
variance_ratios = []

for n in components:
    pca = PCA(n_components=n)
    X_reduced = pca.fit_transform(X_scaled)
    variance_ratios.append(np.sum(pca.explained_variance_ratio_))
    print(f"PCA with {n} components explained variance:", np.sum(pca.explained_variance_ratio_))

# ===========================
# STEP 4: Plot Cumulative Explained Variance
# ===========================
plt.figure()
plt.plot(components, variance_ratios, marker='o')
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance vs Components")
plt.grid(True)
plt.savefig("../outputs/pca_variance_plot.png")
plt.close()

# ===========================
# STEP 5: Reduce dataset to optimal components (e.g., 30)
# ===========================
pca = PCA(n_components=30)
X_pca = pca.fit_transform(X_scaled)

# ===========================
# STEP 6: Train Logistic Regression on Original Data
# ===========================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)

acc_original = accuracy_score(y_test, y_pred)
print("Accuracy (Original):", acc_original)

# ===========================
# STEP 7: Train Logistic Regression on Reduced Data
# ===========================
X_train_pca, X_test_pca, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, random_state=42)

lr_pca = LogisticRegression(max_iter=1000)
lr_pca.fit(X_train_pca, y_train)
y_pred_pca = lr_pca.predict(X_test_pca)

acc_pca = accuracy_score(y_test, y_pred_pca)
print("Accuracy (After PCA):", acc_pca)

# Save accuracy comparison
with open("../outputs/accuracy_comparison.txt", "w") as f:
    f.write(f"Accuracy (Original): {acc_original}\n")
    f.write(f"Accuracy (After PCA - 30 components): {acc_pca}\n")

# ===========================
# STEP 8: PCA 2D Visualization
# ===========================
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)

plt.figure(figsize=(8,6))
scatter = plt.scatter(X_2d[:,0], X_2d[:,1], c=y, cmap='tab10', s=10)
plt.colorbar(scatter)
plt.title("PCA 2D Visualization of Digits Dataset")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.savefig("../outputs/pca_2d_scatter.png")
plt.close()

print("Task 13 Completed. Outputs saved in ../outputs/")
