# Pattern Recognition — Assignment 2

This repository contains the complete implementation for the 2nd Assignment of the **Pattern Recognition** course, part of the Graduate Program in Electrical and Computer Engineering (PPGEEC) at the Federal University of Ceará (UFC - Sobral).

The project covers regression modeling, Multi-Layer Perceptron (MLP) networks, and Radial Basis Function (RBF) networks implemented from scratch in **GNU Octave**.

---

## 📂 Project Structure

The repository is organized following modular development best practices:

```text
├── data/
│   └── column_3C.dat          # Vertebral Column dataset (Question 3)
├── functions/
│   └── mspace_dist2.m         # Vectorized pairwise distance calculation
├── report/
│   └── figures/               # Automatically generated plots for the PDF report
├── q1_regressao.m             # Script for Question 1 (Multiple Linear Regression)
├── q2_mlp_xor.m               # Script for Question 2 (MLP for XOR logic gate)
├── q3_rbf_vertebral.m         # Script for Question 3 (RBF for Vertebral Pathology)
└── README.md                  # Project instructions and documentation
```

### 🛠️ Implemented Problems
#### 1. Multiple Linear Regression (q1_regressao.m)
    Objective: Find the optimal regression plane for a 3D dataset using the analytical Least Squares Method (LSM) via the Normal Equation:$$\boldsymbol{\beta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$Evaluation: Model fitting variance is measured using the Coefficient of Determination ($R^2$).Output: Generates a 3D scatter plot fitted with the calculated regression plane.
 
 #### 2. Multi-Layer Perceptron for XOR Gate (q2_mlp_xor.m)
 
    Objective: Solve the non-linearly separable XOR problem using an MLP architecture ($2 \rightarrow 2 \rightarrow 1$) built entirely from basic matrix operations.Optimization: Implements the Backpropagation algorithm using the logistic sigmoid activation function.Output: Tracks convergence via a Mean Squared Error (MSE) evolution curve and launches a step-by-step interactive command-line testing session.
 
 #### 3. Radial Basis Function Network (q3_rbf_vertebral.m)
    Objective: Classify the 3-class Vertebral Column dataset (Disk Hernia, Spondylolisthesis, and Normal patterns).
    Validation Strategy: Evaluated under a strict Leave-One-Out (LOO) cross-validation loop ($N = 310$ folds).
    Numerical Stability: Uses Z-score standardization for scale-sensitive distances and applies Tikhonov Regularization ($\lambda = 10^{-4}$) to safely solve hidden-to-output matrix structures without matrix singular warnings.
    Output: Displays statistical classification summaries and exports a crisp heatmap representing the final Confusion Matrix.
    
### 🚀 How to Run
#### Prerequisites
    Make sure you have GNU Octave installed on your machine (compatible with version 11.1.0 and earlier).
#### Execution Steps

1. Clone this repository to your local machine:
   ```Bash
   git clone https://github.com/JonasFortes12/multiple-regression-and-MLP-RBF-neural-networks.git
   
   cd multiple-regression-and-MLP-RBF-neural-networks
   ```
2. Open Octave within the root directory of the project.
3. Run any of the main problem scripts directly from the Octave prompt:
   - To evaluate the Regression Plane: Snippet de código q1_regressao
   - To train and test the XOR Gate: Snippet de código q2_mlp_xor
   - To execute Leave-One-Out validation on the RBF network: Snippet de código q3_rbf_vertebral
