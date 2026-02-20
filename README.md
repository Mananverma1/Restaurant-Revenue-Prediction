# 🍽️ Restaurant Revenue Prediction — Advanced ML Pipeline

**Author:** Manan Verma

**Project Type:** Machine Learning — Regression / Revenue Forecasting

## About

This project builds a complete machine learning system to predict restaurant revenue based on operational factors such as number of menu items, orders placed, food category, city, and franchise status. The goal is to help restaurant businesses forecast earnings accurately and make smarter, data-driven decisions.

The notebook walks through a full end-to-end pipeline — from raw data exploration to model deployment preparation — covering advanced techniques including VIF analysis for multicollinearity detection, PCA for dimensionality reduction, feature engineering, and hyperparameter tuning using GridSearchCV. Nine regression models are trained and compared, with Gradient Boosting emerging as the best performer at 98.31% accuracy (R²).

## Business Context

The restaurant industry operates on thin margins where pricing strategy, menu optimization, and location decisions can make or break profitability. This project provides a data-driven approach to revenue forecasting, enabling restaurant owners and managers to understand which operational factors most directly influence their earnings and plan accordingly.

## Objective

- Predict restaurant revenue based on operational and categorical features
- Compare multiple regression algorithms to identify the best-performing model
- Apply feature engineering and PCA to improve model performance
- Tune hyperparameters to maximize predictive accuracy
- Save and deploy the final model for real-world use

## Dataset

**Dataset:** Revenue Prediction — Restaurant Dataset
**Source:** `revenue_prediction.csv`

| Property | Value |
|---|---|
| Samples | 100 restaurants |
| Features | 8 original columns |
| Target | Revenue (in INR) |
| Cities | Bengaluru, Mumbai, Pune, Noida, Gurugram |
| Missing Values | None |

## Business Questions Addressed

- Which operational factors most strongly influence restaurant revenue?
- How does order volume compare to menu size in predicting revenue?
- Do franchise restaurants consistently outperform independent ones?
- Which food categories and cities generate the highest average revenue?
- How accurately can we forecast revenue for a new restaurant?

## Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Pickle
- Jupyter Notebook

## Approach

### 1. Data Loading and Inspection
- Loaded dataset using Pandas
- Inspected shape, column types, and statistical summary
- Confirmed zero missing values across all 8 columns

### 2. Exploratory Data Analysis (EDA)
- Revenue distribution analysis — right-skewed with mean of ₹43.9 lakh
- Correlation analysis: Order_Placed (0.93) and No_Of_Item (0.89) are strongest predictors
- Categorical analysis by franchise status, food category, and city
- Steak and Pizza categories show highest average revenue
- Pune and Noida lead among cities in average revenue

### 3. Data Preprocessing & Feature Engineering
- Dropped non-predictive columns (Id, Name)
- Label-encoded Franchise, Category, and City columns
- Engineered 7 new features:
  - Revenue_Per_Order, Revenue_Per_Item, Orders_Per_Item
  - Log_Orders, Log_Items (log transformations)
  - Orders_Squared, Items_Squared (polynomial features)
  - Orders_Items_Interaction (interaction term)
- Expanded from 6 to 13 features after engineering

### 4. VIF Analysis (Multicollinearity Check)
- Checked all feature pairs for correlation above |r| > 0.9
- Found 15 highly correlated feature pairs (expected due to engineered features)
- Informed model selection toward regularized and tree-based algorithms

### 5. Principal Component Analysis (PCA)
- Applied PCA to 13 scaled features
- PC1 alone captures 56.95% of total variance
- 6 components sufficient for 97.5% variance retention
- Confirmed strong multicollinearity concentration in few principal directions

### 6. Model Training and Comparison
- 80/20 train-test split with StandardScaler applied on training data only
- Trained 9 regression models: Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Gradient Boosting, SVR, KNN

### 7. Hyperparameter Tuning
- Applied GridSearchCV with 5-fold cross-validation on Random Forest and Gradient Boosting
- Best Gradient Boosting params: `learning_rate=0.2`, `max_depth=3`, `n_estimators=200`
- Best CV Score: 0.9554

### 8. Model Deployment Preparation
- Saved final model as `revenue_model.pkl` using Python's pickle library
- Saved scaler as `revenue_scaler.pkl` for consistent preprocessing at inference time
- Demonstrated live prediction on a new restaurant sample

## Key Insights

- Gradient Boosting achieved the best performance with R² of 0.9831 and MAPE of only 3.54%
- Order volume (Log_Orders, Order_Placed) is the single most important revenue driver
- Menu size contributes significantly, especially through non-linear terms (Items_Squared)
- Franchise status, city, and food category have minimal direct effect on revenue prediction
- Feature engineering substantially improved model quality over raw features alone
- SVR failed to generalize on this dataset due to poor scaling sensitivity and small sample size

## Results

| Model | R² Score | RMSE | MAE |
|---|---|---|---|
| **Gradient Boosting** | **0.9789** | 1,75,880 | 1,35,189 |
| ElasticNet | 0.9737 | 1,96,324 | 1,39,107 |
| Linear Regression | 0.9637 | 2,30,479 | 1,46,942 |
| Random Forest | 0.9618 | 2,36,556 | 1,58,069 |
| Ridge | 0.9580 | 2,48,105 | 1,66,583 |
| Lasso | 0.9567 | 2,51,692 | 1,79,855 |
| KNN | 0.9066 | 3,69,786 | 3,06,947 |
| Decision Tree | 0.9041 | 3,74,713 | 2,77,134 |
| SVR | -0.0000 | 12,10,076 | 9,82,908 |

**Final Model (Tuned Gradient Boosting):**

| Metric | Score |
|---|---|
| R² Score | 0.9831 |
| RMSE | ₹1,57,252 |
| MAE | ₹1,21,634 |
| MAPE | 3.54% |

## Business Value

- Enables restaurant owners to forecast revenue with ~96.5% accuracy before opening or expanding
- Identifies order volume and menu size as the primary operational levers to focus on
- Supports investment decisions around franchise models, city selection, and menu diversification
- Provides a deployable, reusable model ready for integration into restaurant management systems

## Project Structure

```
restaurant-revenue-prediction/
│
├── Restaurant_Revenue_Prediction.ipynb    # Main Jupyter Notebook
├── revenue_prediction.csv                 # Dataset
├── revenue_model.pkl                      # Saved trained model
├── revenue_scaler.pkl                     # Saved StandardScaler
└── README.md                              # Project documentation
```

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/Mananverma1/restaurant-revenue-prediction.git
cd restaurant-revenue-prediction
```

**2. Install dependencies**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy jupyter
```

**3. Launch the notebook**
```bash
jupyter notebook Restaurant_Revenue_Prediction.ipynb
```

## License

This project is licensed under the MIT License.
