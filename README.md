NBA MVP Championship Prediction: A Machine Learning Analysis
Project Overview
This project explores the correlation between winning the NBA Regular Season MVP award and securing a Championship title in the same season. Using historical data of NBA Finals and MVP winners, I developed a machine learning pipeline to analyze and predict the likelihood of an MVP winner becoming a champion.

The analysis focuses on identifying era-specific trends and player-specific physical attributes that historically align with championship success.

Data Science Methodology
1. Data Cleaning and Pre-processing
The dataset underwent a rigorous cleaning process to ensure integrity. Missing values were handled, and the data was filtered to include relevant historical records. To ensure the model remains a valid predictive tool, Data Leakage was strictly avoided by utilizing only features that are known at the end of the regular season, prior to the start of the NBA Finals.

2. Feature Engineering
Key features were engineered to provide the model with better context:

Decade Analysis: Years were grouped into decades to capture stylistic changes in the NBA over time.

One-Hot Encoding: Categorical data, such as player positions, were transformed into binary features using One-Hot Encoding to allow for mathematical processing.

Target Variable: A binary label was created to represent the "MVP Curse" (1 if the MVP's team won the championship, 0 otherwise).

3. Machine Learning Model
I utilized a Random Forest Classifier with the following configuration:

Estimators: 100 decision trees.

Training Split: 80% training data, 20% testing data.

Class Weighting: Balanced to account for any historical skew in championship outcomes.

Model Evaluation and Results
The performance of the model was evaluated using advanced metrics to ensure a deep understanding beyond simple accuracy:

Confusion Matrix: Utilized to identify the frequency of False Positives (over-optimism) vs. False Negatives (missed predictions).

Precision and Recall: Calculated to assess the model's reliability in identifying true championship contenders.

Feature Importance: An analysis was conducted to determine which attributes (e.g., player height, position, or era) had the most significant impact on the model's decisions.

Technical Stack
Language: Python

Data Manipulation: Pandas

Machine Learning: Scikit-learn

Visualization: Matplotlib, Seaborn

Usage
To replicate the findings:

Ensure NBA Finals and MVP.csv is in the project directory.

Install dependencies: pip install pandas scikit-learn matplotlib seaborn.

Run the analysis: python main.py.
