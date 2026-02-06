# Task-13: PCA – Dimensionality Reduction

## Objective
Apply Principal Component Analysis (PCA) to the Sklearn Digits dataset to reduce dimensionality while retaining maximum variance.

## Steps Performed
1. Loaded the Digits dataset.
2. Standardized features using StandardScaler.
3. Applied PCA with 2, 10, 30, 50 components.
4. Plotted cumulative explained variance.
5. Reduced dataset to 30 principal components.
6. Trained Logistic Regression on:
   - Original dataset
   - PCA-reduced dataset
7. Compared accuracies.
8. Visualized data using PCA 2D scatter plot.

## Outputs
- `pca_variance_plot.png` → Explained variance vs components  
- `pca_2d_scatter.png` → 2D visualization of digit clusters  
- `accuracy_comparison.txt` → Original vs PCA accuracy  

## Key Learning
PCA helps reduce dimensionality while maintaining most information, improving efficiency and interpretability.
