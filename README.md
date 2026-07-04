 # Customer Segmentation and Counterfactual Revenue Forecasting

 Project Overview

Businesses often run promotions for every customer, assuming that discounts will increase sales. However, not every customer responds positively to promotions, which can lead to unnecessary revenue loss.

This project uses Machine Learning to identify different customer segments and predict which customers are most likely to respond to promotional offers. Instead of offering discounts to everyone, businesses can target only the customers who are likely to make additional purchases, reducing promotional costs while maximizing revenue.

---

 Objectives

- Analyze customer purchasing behavior using historical sales data.
- Segment customers based on their buying patterns.
- Predict customer response to promotional offers.
- Estimate the cost of targeted promotions.
- Compare targeted promotions with mass promotions to identify potential savings.

---

 Dataset

The project uses the Superstore Sales Dataset, which contains information such as:

- Order Details
- Customer Information
- Product Category
- Sales
- Profit
- Quantity
- Discount
- Order Date

---

 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Pickle

---

 Project Workflow

1. Data Preprocessing

- Loaded the Superstore dataset
- Converted order dates into datetime format
- Filtered data for the latest 12 months
- Created a Promotion flag based on discounts
- Removed duplicate records
- Removed invalid sales and quantity values
- Encoded product categories

---

2. Feature Engineering

Created customer-level features including:

- **Recency** – Days since last purchase
- **Frequency** – Number of unique orders
- **Monetary Value** – Total customer spending
- **Average Discount**
- **Average Profit**
- **Category Diversity** – Number of different product categories purchased

These features form the RFM-style customer profile used for segmentation.



 3. Customer Segmentation
    
The customer features were standardized using StandardScaler

Customers were grouped into 4 clusters using the K-Means Clustering algorithm.

The cluster profiles help identify different customer behaviors such as:

- High-value customers
- Frequent buyers
- Discount-sensitive customers
- Low-engagement customers



 4. Promotion Response Analysis

A promotion indicator was created using discount information.

The project compares:

- Revenue generated with promotions
- Revenue generated without promotions

Customer promotion response was determined by checking whether their average sales increased when promotions were offered.



5. Promotion Response Prediction

A Random Forest Classifier was trained to predict whether a customer is likely to respond to a promotional offer.
Input features include:

- Recency
- Frequency
- Monetary Value
- Average Discount
- Average Profit
- Category Diversity
- Customer Cluster

---

6. Model Evaluation
The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

These metrics help measure how effectively the model predicts customer promotion responses.



7. Counterfactual Revenue Forecasting
Instead of sending promotions to every customer, the model predicts customers with a high probability of responding.
Customers with a response probability greater than 0.60 are selected for targeted promotions.

The project then estimates:
- Expected discount cost
- Cost of mass promotions
- Potential savings achieved through targeted promotions
This demonstrates how data-driven marketing strategies can reduce promotional expenses while maintaining customer engagement.


 Saved Models
The trained models are saved for future use:
- `kmeans_model.pkl`
- `promo_model.pkl`
- `scaler.pkl`

Additional versions:
- `promo_model1.pkl`
- `scaler1.pkl`
- `kmeans.pkl`


 Results:
The project successfully:

- Segmented customers into meaningful groups.
- Predicted customers who are likely to respond to promotions.
- Estimated promotional costs.
- Demonstrated that targeted promotions can significantly reduce unnecessary discount expenses compared to mass promotions.

Future Improvements
Some possible enhancements include:
- Hyperparameter tuning for improved prediction accuracy.
- Testing additional clustering algorithms such as DBSCAN or Hierarchical Clustering.
- Building an interactive dashboard using Streamlit.
- Deploying the model as a web application.
- Using uplift modeling or causal inference techniques for more accurate counterfactual analysis.


Repository Structure
├── Superstore.csv
├── Customer_Segmentation_and_Counterfactual_Revenue_Forecasting.ipynb
├── kmeans_model.pkl
├── scaler.pkl
├── promo_model.pkl
├── promo_model1.pkl
├── scaler1.pkl
├── kmeans.pkl
├── README.md
```

---

 Author
Maria Magdalene
M.Sc. Data Science
This project was developed as part of my machine learning portfolio to explore customer analytics, predictive modeling, and data-driven marketing strategies.
