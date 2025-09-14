```markdown
# FraudLens: Real-time Credit Card Anomaly Detection with Graph Neural Networks

## Overview

FraudLens is a real-time credit card fraud detection system designed to identify anomalous transaction patterns and relationships using graph neural networks (GNNs). This project aims to leverage the power of GNNs to detect fraudulent activities by analyzing transaction graphs, where nodes represent transactions and edges represent relationships between them. By learning the normal transaction patterns within the graph, the system can effectively flag suspicious transactions in real-time.

## How to Run

To run FraudLens, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd FraudLens
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**
    ```bash
    python main.py
    ```

## Example Output

After running `main.py`, the system will process transactions and output a fraud score for each transaction. Transactions with a high fraud score are considered potentially fraudulent. The output will likely include:

*   **Transaction ID:** The unique identifier for the transaction.
*   **Fraud Score:** A numerical score indicating the likelihood of the transaction being fraudulent (e.g., between 0 and 1, where higher values indicate higher likelihood).
*   **Prediction:** A binary classification (e.g., "Fraudulent" or "Not Fraudulent") based on a defined threshold on the fraud score.

For example:

```
Transaction ID: 12345, Fraud Score: 0.85, Prediction: Fraudulent
Transaction ID: 67890, Fraud Score: 0.12, Prediction: Not Fraudulent
```

**Note:** The specific output format and content may vary depending on the implementation details within `main.py` and the data being processed.
```