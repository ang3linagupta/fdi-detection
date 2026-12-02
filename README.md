# Pre-Clearing False Data Injection Attack Detection in Electricity Markets

**Pre-Clearing False Data Injection Attack Detection in Electricity Markets** presents a machine learning-based cybersecurity framework for detecting False Data Injection Attacks (FDIA) before electricity market clearing. The research compares a temporal Long Short-Term Memory (LSTM) model with a snapshot-based XGBoost classifier to investigate whether short-term temporal information improves attack detection. Using a synthetic CIGRE MV 14-bus electricity market simulation, the study evaluates five attack classes and examines the detection of subtle Load/Generation manipulation. The findings show that both models achieve over 96% overall accuracy, while XGBoost performs better in detecting the most challenging Load/Generation attack.

## Technologies Used

1. **Programming Language:** Python
2. **Machine Learning:** XGBoost (Gradient Boosting)
3. **Deep Learning:** Long Short-Term Memory (LSTM)
4. **Electricity Grid Modeling:** CIGRE MV 14-bus Benchmark Network
5. **Data Preprocessing:** Feature Standardization, Sliding Window Construction
6. **Class Balancing:** Synthetic Minority Oversampling Technique (SMOTE)
7. **Evaluation Metrics:** Accuracy, Precision, Recall, F1-Score

---

## Features

### 1. Electricity Market Simulation

- **CIGRE MV 14-Bus Benchmark:** Uses a simplified electricity grid environment for market simulation
- **Two-Year Simulation:** Generates hourly electricity market data across two simulated years
- **Normal Market Behavior:** Models electricity demand, generator bid prices, and network constraints
- **Seasonal Cable Derating:** Incorporates seasonal variations in line-rating capacity
- **Scheduled Maintenance:** Models planned maintenance to distinguish normal operational changes from suspicious activity

### 2. False Data Injection Attack Modeling

- **Five Attack Classes:** Implements Line Rating, Coordinated Bid, Topology, Load/Generation, and Multi-Vector attacks
- **Market Data Manipulation:** Simulates attacks by modifying declared electricity demand, generator bids, and network constraints
- **Load/Generation Attack:** Models subtle manipulation of declared load and generator bid prices
- **Multi-Vector Attack:** Combines multiple attack types to evaluate detection under coordinated manipulation
- **Attack Classification:** Assigns labels to normal market intervals and five attack categories

### 3. Feature Engineering and Data Preprocessing

- **Nine-Feature Representation:** Extracts nine pre-dispatch features from declared market information
- **Supply Spread Analysis:** Uses the ratio of maximum to minimum generator bid prices to identify coordinated bid manipulation
- **Topology Attack Signal:** Identifies suspicious line outages outside scheduled maintenance hours
- **Load-Price Interaction:** Captures the relationship between declared electricity demand and generator bid prices
- **Feature Standardization:** Standardizes input features to improve model training
- **Class Balancing:** Applies SMOTE to balance the training dataset while preserving the original test distribution

### 4. Temporal LSTM-Based Attack Detection

- **Six-Hour Sliding Window:** Processes six consecutive hourly intervals to classify the current market interval
- **Temporal Dependency Learning:** Captures short-term relationships between consecutive market intervals
- **Deep Learning Architecture:** Uses an LSTM layer with 64 hidden units, dropout, and a fully connected classification layer
- **Multi-Class Classification:** Classifies normal intervals and five types of false data injection attacks
- **Temporal Context Analysis:** Investigates whether information from the five preceding hours improves detection of subtle attacks

### 5. Snapshot-Based XGBoost Detection

- **Gradient Boosting Classification:** Uses XGBoost for detecting false data injection attacks
- **Current-Interval Analysis:** Classifies each market interval using only its current nine features
- **Snapshot-Based Detection:** Evaluates attacks independently without incorporating information from preceding hours
- **Comparative Benchmarking:** Serves as the baseline model for evaluating the temporal LSTM approach
- **Identical Test Conditions:** Uses the same held-out test dataset as the LSTM model for fair comparison

### 6. Performance Evaluation and Comparative Analysis

- **Overall Detection Accuracy:** Evaluates the overall classification performance of both models
- **Class-Wise Evaluation:** Measures precision, recall, and F1-score for normal intervals and each attack class
- **Macro-F1 Comparison:** Compares performance across all six classification categories
- **T4 Attack Detection:** Specifically investigates the most challenging Load/Generation attack
- **Temporal vs. Snapshot Analysis:** Examines whether incorporating short-term temporal information improves attack detection

### 7. Research Results and Key Findings

- **High Overall Accuracy:** Both models achieve more than 96% overall accuracy
- **XGBoost Performance:** Achieves 97.4% accuracy and 84.7% macro-F1
- **LSTM Performance:** Achieves 96.9% accuracy and 83.0% macro-F1
- **Strong Attack Detection:** Both models achieve 100% recall for Coordinated Bid and Topology attacks
- **Difficult Attack Detection:** Load/Generation manipulation remains the most challenging attack class
- **Research Conclusion:** Short-term temporal memory does not improve Load/Generation attack detection under the experimental conditions tested

The research highlights that improving the available feature information and modeling realistic multi-hour attack campaigns may be more effective directions for enhancing pre-clearing false data injection attack detection in electricity markets.
:::
