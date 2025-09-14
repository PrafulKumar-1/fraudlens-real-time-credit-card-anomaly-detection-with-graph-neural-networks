import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# Generate synthetic credit card transaction data
def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    data = {
        'amount': np.random.rand(num_samples) * 100,
        'transaction_time': np.random.randint(0, 24, num_samples),
        'merchant_id': np.random.randint(0, 50, num_samples),
        'user_id': np.random.randint(0, 100, num_samples),
        'is_fraud': np.random.choice([0, 1], num_samples, p=[0.95, 0.05]) # 5% fraud rate
    }
    return pd.DataFrame(data)

# Create graph edges based on user and merchant interactions
def create_graph_edges(df):
    user_merchant_edges = []
    for index, row in df.iterrows():
        user = row['user_id']
        merchant = row['merchant_id'] + 100 # Offset merchant IDs to avoid overlap with user IDs
        user_merchant_edges.append([user, merchant])
        user_merchant_edges.append([merchant, user]) # Undirected graph
    return torch.tensor(user_merchant_edges, dtype=torch.long).t().contiguous()

# Define a simple Graph Convolutional Network (GCN) model
class GCN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels):
        super(GCN, self).__init__()
        torch.manual_seed(12345)
        self.conv1 = GCNConv(num_node_features, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1) # Output 1 value for fraud score

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return torch.sigmoid(x) # Sigmoid for probability output

# Main execution
if __name__ == '__main__':
    # 1. Data Generation
    df = generate_synthetic_data(num_samples=1000)

    # 2. Graph Construction
    edge_index = create_graph_edges(df)

    # 3. Node Features
    # Combine amount and transaction time as node features
    node_features = torch.tensor(df[['amount', 'transaction_time']].values, dtype=torch.float)

    # 4. Labels
    labels = torch.tensor(df['is_fraud'].values, dtype=torch.float)

    # 5. Create PyTorch Geometric Data object
    data = Data(x=node_features, edge_index=edge_index, y=labels)

    # 6. Split data into training and testing sets
    train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)

    train_indices, test_indices = train_test_split(np.arange(data.num_nodes), test_size=0.2, random_state=42)

    train_mask[train_indices] = True
    test_mask[test_indices] = True

    data.train_mask = train_mask
    data.test_mask = test_mask

    # 7. Model Training
    model = GCN(num_node_features=data.num_node_features, hidden_channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCELoss()

    def train():
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask].flatten(), data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        return loss.item()

    def test():
        model.eval()
        out = model(data.x, data.edge_index)
        pred = out[data.test_mask].flatten().detach().numpy()
        ground_truth = data.y[data.test_mask].numpy()
        auc = roc_auc_score(ground_truth, pred)
        return auc

    for epoch in range(1, 51):
        loss = train()
        auc = test()
        print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, AUC: {auc:.4f}')