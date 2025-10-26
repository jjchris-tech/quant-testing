"""
Neural network models using PyTorch
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path


class SimpleNN(nn.Module):
    """Simple feed-forward neural network for regression"""

    def __init__(self, input_dim, hidden_dims=[64, 32], dropout=0.2):
        super(SimpleNN, self).__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze()


def train_neural_net(train_df, val_df, config):
    """
    Train neural network with early stopping

    Args:
        train_df: Training DataFrame
        val_df: Validation DataFrame
        config: Configuration dict or object

    Returns:
        tuple: (model, training_history)
    """
    print("\n" + "="*80)
    print("TRAINING NEURAL NETWORK")
    print("="*80)

    # Prepare data
    exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'target']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]

    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df['target'].values.astype(np.float32)
    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df['target'].values.astype(np.float32)

    print(f"\nData shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_val: {X_val.shape}")
    print(f"  y_val: {y_val.shape}")

    # Get NN params from config
    if isinstance(config, dict):
        nn_config = config['model']['nn_params']
    else:
        nn_config = config.model.nn_params

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    X_val_tensor = torch.FloatTensor(X_val).to(device)
    y_val_tensor = torch.FloatTensor(y_val).to(device)

    # Create data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=nn_config['batch_size'],
        shuffle=True
    )

    # Initialize model
    input_dim = X_train.shape[1]
    model = SimpleNN(
        input_dim=input_dim,
        hidden_dims=nn_config['hidden_dims'],
        dropout=nn_config['dropout']
    ).to(device)

    print(f"\nModel architecture:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=nn_config['learning_rate'])

    # Training parameters
    epochs = nn_config['epochs']
    patience = nn_config['early_stopping_patience']
    best_val_loss = float('inf')
    patience_counter = 0

    # Training history
    history = {
        'epoch': [],
        'train_loss': [],
        'val_loss': []
    }

    print(f"\nTraining parameters:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {nn_config['batch_size']}")
    print(f"  Learning rate: {nn_config['learning_rate']}")
    print(f"  Early stopping patience: {patience}")

    print(f"\nStarting training...")

    for epoch in range(epochs):
        # Training phase
        model.train()
        train_losses = []

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = np.mean(train_losses)

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()

        # Record history
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # Print progress
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:3d}/{epochs}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            # Save best model
            if isinstance(config, dict):
                models_dir = config['output']['models_dir']
            else:
                models_dir = config.output.models_dir

            models_path = Path(models_dir)
            models_path.mkdir(parents=True, exist_ok=True)

            best_model_path = models_path / "best_nn.pth"
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n  Early stopping triggered at epoch {epoch}")
                break

    print(f"\n✓ Training completed")
    print(f"  Best validation loss: {best_val_loss:.6f}")
    print(f"  Final training loss: {train_loss:.6f}")

    # Load best model
    model.load_state_dict(torch.load(best_model_path))
    print(f"\nBest model loaded from {best_model_path}")

    # Save training history
    history_df = pd.DataFrame(history)
    history_file = models_path / "nn_history.csv"
    history_df.to_csv(history_file, index=False)
    print(f"Training history saved to {history_file}")

    # Save feature names for later use
    feature_names_file = models_path / "nn_feature_names.txt"
    with open(feature_names_file, 'w') as f:
        for feat in feature_cols:
            f.write(f"{feat}\n")
    print(f"Feature names saved to {feature_names_file}")

    print("="*80)

    return model, history_df


def predict_with_nn(model, X, device=None):
    """
    Make predictions with trained neural network

    Args:
        model: Trained PyTorch model
        X: Input features (numpy array or DataFrame)
        device: PyTorch device

    Returns:
        numpy array of predictions
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model.eval()

    # Convert to tensor
    if isinstance(X, pd.DataFrame):
        X = X.values

    X_tensor = torch.FloatTensor(X.astype(np.float32)).to(device)

    with torch.no_grad():
        predictions = model(X_tensor).cpu().numpy()

    return predictions


if __name__ == "__main__":
    import yaml

    # Load config
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    print("Neural network model module loaded successfully")
