import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense, LSTM, RepeatVector, TimeDistributed
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import seaborn as sns
from scipy import signal
import time
import os

# Create directories for outputs
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)

def log_message(message, log_file='results/log.txt'):
    """Log messages to a file and print to console"""
    print(message)
    with open(log_file, 'a') as f:
        f.write(f"{message}\n")

def load_and_analyze_data(x_path, y_path):
    """Load data and perform initial analysis"""
    log_message("\n=== Loading and analyzing data ===")
    
    # Load data
    X = np.load(x_path)
    y = np.load(y_path)
    
    # Basic information
    log_message(f"X shape: {X.shape}")
    log_message(f"y shape: {y.shape}")
    
    # Analyze labels
    unique_labels, counts = np.unique(y, return_counts=True)
    log_message(f"Unique labels: {unique_labels}")
    log_message(f"Label counts: {counts}")
    
    # Check for NaN values
    nan_count_X = np.isnan(X).sum()
    nan_count_y = np.isnan(y).sum()
    log_message(f"NaN values in X: {nan_count_X}")
    log_message(f"NaN values in y: {nan_count_y}")
    
    # Handle NaN values in y
    if nan_count_y > 0:
        log_message(f"Removing {nan_count_y} samples with NaN labels")
        valid_indices = ~np.isnan(y)
        X = X[valid_indices]
        y = y[valid_indices]
    
    # Convert continuous labels to binary for anomaly detection
    # Assuming higher values indicate more severe anomalies
    # We'll use the median as a threshold for this example
    threshold = np.median(y)
    y_binary = (y > threshold).astype(int)
    log_message(f"Converted to binary labels using threshold {threshold}")
    log_message(f"Normal samples (0): {np.sum(y_binary == 0)}")
    log_message(f"Anomaly samples (1): {np.sum(y_binary == 1)}")
    
    return X, y, y_binary

def extract_features(X, sampling_rate=575, window_size=34500):
    """Extract time and frequency domain features from vibration data"""
    log_message("\n=== Extracting features ===")
    start_time = time.time()
    
    n_samples = X.shape[0]
    
    # Initialize feature array
    # Now extracting 35 features per sample
    features = np.zeros((n_samples, 35))
    
    for i in range(n_samples):
        signal_window = X[i]
        
        # Time domain features
        features[i, 0] = np.mean(signal_window)  # Mean
        features[i, 1] = np.std(signal_window)   # Standard deviation
        features[i, 2] = np.max(signal_window)   # Maximum
        features[i, 3] = np.min(signal_window)   # Minimum
        features[i, 4] = np.median(signal_window)  # Median
        features[i, 5] = np.percentile(signal_window, 25)  # 25th percentile
        features[i, 6] = np.percentile(signal_window, 75)  # 75th percentile
        features[i, 7] = np.sum(np.abs(signal_window))  # Sum of absolute values
        features[i, 8] = np.sqrt(np.mean(signal_window**2))  # Root mean square
        features[i, 9] = np.max(signal_window) - np.min(signal_window)  # Range
        features[i, 10] = np.sum(signal_window**2)  # Energy
        
        # Calculate skewness
        mean = np.mean(signal_window)
        std = np.std(signal_window)
        if std > 0:
            features[i, 11] = np.mean(((signal_window - mean) / std) ** 3)  # Skewness
        else:
            features[i, 11] = 0
            
        # Calculate kurtosis
        if std > 0:
            features[i, 12] = np.mean(((signal_window - mean) / std) ** 4) - 3  # Kurtosis
        else:
            features[i, 12] = 0
        
        # Frequency domain features
        freqs, psd = signal.welch(signal_window, fs=sampling_rate, nperseg=min(1024, window_size))
        
        features[i, 13] = np.sum(psd)  # Total power
        features[i, 14] = np.mean(psd)  # Mean power
        features[i, 15] = np.std(psd)   # Standard deviation of power
        features[i, 16] = np.max(psd)   # Peak power
        
        # Dominant frequency
        features[i, 17] = freqs[np.argmax(psd)]
        
        # Power in different frequency bands
        # Low frequency (0-50 Hz)
        low_freq_mask = (freqs >= 0) & (freqs <= 50)
        features[i, 18] = np.sum(psd[low_freq_mask])
        
        # Medium frequency (50-150 Hz)
        mid_freq_mask = (freqs > 50) & (freqs <= 150)
        features[i, 19] = np.sum(psd[mid_freq_mask])
        
        # High frequency (150+ Hz)
        high_freq_mask = freqs > 150
        features[i, 20] = np.sum(psd[high_freq_mask])
        
        # Spectral entropy
        psd_norm = psd / np.sum(psd)
        psd_norm = psd_norm[psd_norm > 0]  # Avoid log(0)
        features[i, 21] = -np.sum(psd_norm * np.log2(psd_norm))
        
        # Spectral centroid
        if np.sum(psd) > 0:
            features[i, 22] = np.sum(freqs * psd) / np.sum(psd)
        else:
            features[i, 22] = 0
        
        # Additional frequency domain features
        # Zero crossing rate
        features[i, 23] = ((signal_window[:-1] * signal_window[1:]) < 0).sum()
        
        # Spectral flatness
        if np.sum(psd) > 0:
            features[i, 24] = np.exp(np.mean(np.log(psd + 1e-12))) / np.mean(psd)
        else:
            features[i, 24] = 0
            
        # Spectral rolloff (95%)
        cumsum = np.cumsum(psd)
        if cumsum[-1] > 0:
            threshold = 0.95 * cumsum[-1]
            features[i, 25] = freqs[np.where(cumsum >= threshold)[0][0]]
        else:
            features[i, 25] = 0
            
        # Harmonic ratio
        fft = np.fft.rfft(signal_window)
        magnitude = np.abs(fft)
        if len(magnitude) > 1:
            features[i, 26] = magnitude[1] / (np.sum(magnitude[2:]) + 1e-12)
        else:
            features[i, 26] = 0
            
        # Wavelet features (approximate)
        coeffs = np.abs(np.fft.rfft(signal_window[:1024]))
        features[i, 27] = np.mean(coeffs[:32])  # Low freq energy
        features[i, 28] = np.mean(coeffs[32:64])  # Mid freq energy
        features[i, 29] = np.mean(coeffs[64:])  # High freq energy
        
        # Additional statistical features
        features[i, 30] = np.mean(np.diff(signal_window))  # Mean derivative
        features[i, 31] = np.std(np.diff(signal_window))  # Std of derivative
        features[i, 32] = np.max(np.abs(np.diff(signal_window)))  # Max derivative
        features[i, 33] = np.median(np.abs(np.diff(signal_window)))  # Median derivative
        features[i, 34] = np.sum(np.diff(signal_window) > 0) / len(signal_window)  # Positive derivative ratio
        
        # Progress update every 1000 samples
        if (i + 1) % 1000 == 0:
            log_message(f"Processed {i+1}/{n_samples} samples")
    
    # Check for NaN values and replace with 0
    nan_count = np.isnan(features).sum()
    if nan_count > 0:
        log_message(f"Warning: {nan_count} NaN values found in features, replacing with 0")
        features = np.nan_to_num(features)
    
    log_message(f"Feature extraction completed in {time.time() - start_time:.2f} seconds")
    log_message(f"Feature shape: {features.shape}")
    
    return features

def build_lstm_autoencoder(input_dim, timesteps=7, latent_dim=32):
    """Build LSTM Autoencoder model"""
    features_per_step = input_dim // timesteps
    if features_per_step <= 0:
        raise ValueError(f"Invalid dimensions: input_dim={input_dim} must be divisible by timesteps={timesteps}")
    inputs = Input(shape=(timesteps, features_per_step))
    encoded = LSTM(latent_dim, activation='relu')(inputs)
    decoded = RepeatVector(timesteps)(encoded)
    decoded = LSTM(input_dim//timesteps, activation='relu', return_sequences=True)(decoded)
    autoencoder = Model(inputs, decoded)
    autoencoder.compile(optimizer='adam', loss='mse')
    return autoencoder

def train_anomaly_detection_model(X_train, y_train, X_test, y_test, method='auto'):
    """Train and evaluate anomaly detection model"""
    log_message("\n=== Training anomaly detection model ===")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    if method == 'auto' or method == 'iforest':
        # Try Isolation Forest
        log_message("Training Isolation Forest model...")
        iforest = IsolationForest(n_estimators=200, 
                                max_samples='auto',
                                contamination=0.1,
                                random_state=42)
        iforest.fit(X_train_scaled)
        if_scores_train = -iforest.score_samples(X_train_scaled)
        if_scores_test = -iforest.score_samples(X_test_scaled)
        
        # Find threshold (using 90th percentile of normal samples)
        normal_scores = if_scores_train[y_train == 0]
        threshold = np.percentile(normal_scores, 90)
        
        if_pred_train = (if_scores_train > threshold).astype(int)
        if_pred_test = (if_scores_test > threshold).astype(int)
        
        if method == 'iforest':
            return iforest, scaler, if_pred_train, if_pred_test, if_scores_train, if_scores_test
    
    if method == 'auto' or method == 'ocsvm':
        # Try One-Class SVM
        log_message("Training One-Class SVM model...")
        ocsvm = OneClassSVM(kernel='rbf', 
                           gamma='scale',
                           nu=0.1)  # Expected anomaly ratio
        ocsvm.fit(X_train_scaled[y_train == 0])  # Train only on normal samples
        oc_scores_train = -ocsvm.score_samples(X_train_scaled)
        oc_scores_test = -ocsvm.score_samples(X_test_scaled)
        
        # Find threshold (using 90th percentile of normal samples)
        normal_scores = oc_scores_train[y_train == 0]
        threshold = np.percentile(normal_scores, 90)
        
        oc_pred_train = (oc_scores_train > threshold).astype(int)
        oc_pred_test = (oc_scores_test > threshold).astype(int)
        
        if method == 'ocsvm':
            return ocsvm, scaler, oc_pred_train, oc_pred_test, oc_scores_train, oc_scores_test
    
    if method == 'auto' or method == 'autoencoder':
        # Try LSTM Autoencoder
        log_message("Training LSTM Autoencoder model...")
        
        # Reshape data for LSTM (samples, timesteps, features)
        timesteps = 7  # 35 features can be evenly divided into 7 timesteps (35/7=5)
        features_per_step = X_train_scaled.shape[1] // timesteps
        assert features_per_step > 0, "Invalid feature dimensions for LSTM"
        X_train_reshaped = X_train_scaled.reshape(-1, timesteps, features_per_step)
        X_test_reshaped = X_test_scaled.reshape(-1, timesteps, features_per_step)
        
        # Build and train autoencoder
        autoencoder = build_lstm_autoencoder(X_train_scaled.shape[1])
        early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        history = autoencoder.fit(
            X_train_reshaped[y_train == 0], X_train_reshaped[y_train == 0],
            epochs=100,  # 修改训练轮数为100
            batch_size=64,
            validation_split=0.1,
            callbacks=[early_stopping],
            verbose=0
        )
        
        # Get reconstruction errors
        train_recon = autoencoder.predict(X_train_reshaped)
        train_errors = np.mean(np.square(X_train_reshaped - train_recon), axis=(1,2))
        test_recon = autoencoder.predict(X_test_reshaped)
        test_errors = np.mean(np.square(X_test_reshaped - test_recon), axis=(1,2))
        
        # Invert errors (higher = more anomalous)
        ae_scores_train = -train_errors
        ae_scores_test = -test_errors
        
        # Find threshold (using 90th percentile of normal samples)
        normal_scores = ae_scores_train[y_train == 0]
        threshold = np.percentile(normal_scores, 90)
        
        ae_pred_train = (ae_scores_train > threshold).astype(int)
        ae_pred_test = (ae_scores_test > threshold).astype(int)
        
        if method == 'autoencoder':
            return autoencoder, scaler, ae_pred_train, ae_pred_test, ae_scores_train, ae_scores_test
    
    # If auto mode, compare all models
    if method == 'auto':
        # Evaluate all models
        if_recall = recall_score(y_train, if_pred_train)
        oc_recall = recall_score(y_train, oc_pred_train)
        ae_recall = recall_score(y_train, ae_pred_train)
        
        log_message(f"Model comparison - Isolation Forest Recall: {if_recall:.4f}, "
                   f"One-Class SVM Recall: {oc_recall:.4f}, "
                   f"Autoencoder Recall: {ae_recall:.4f}")
        
        # Select model with highest recall
        models = {
            'iforest': (iforest, if_pred_train, if_pred_test, if_scores_train, if_scores_test),
            'ocsvm': (ocsvm, oc_pred_train, oc_pred_test, oc_scores_train, oc_scores_test),
            'autoencoder': (autoencoder, ae_pred_train, ae_pred_test, ae_scores_train, ae_scores_test)
        }
        best_model = max(['iforest', 'ocsvm', 'autoencoder'], 
                        key=lambda x: recall_score(y_train, models[x][1]))
        
        log_message(f"Selecting {best_model.replace('_', ' ').title()} as the better model")
        return (models[best_model][0], scaler, models[best_model][1], 
                models[best_model][2], models[best_model][3], models[best_model][4])

def evaluate_model(y_true, y_pred, decision_scores, set_name="Test"):
    """Evaluate model performance with various metrics"""
    log_message(f"\n=== {set_name} Set Evaluation ===")
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    log_message(f"Accuracy: {accuracy:.4f}")
    log_message(f"Precision: {precision:.4f}")
    log_message(f"Recall: {recall:.4f}")
    log_message(f"F1 Score: {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    log_message(f"Confusion Matrix:\n{cm}")
    
    # ROC curve and AUC
    fpr, tpr, _ = roc_curve(y_true, decision_scores)
    roc_auc = auc(fpr, tpr)
    log_message(f"ROC AUC: {roc_auc:.4f}")
    
    # Precision-Recall curve and AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, decision_scores)
    pr_auc = auc(recall_curve, precision_curve)
    log_message(f"PR AUC: {pr_auc:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'fpr': fpr,
        'tpr': tpr,
        'precision_curve': precision_curve,
        'recall_curve': recall_curve
    }

def visualize_results(X, y, features, y_binary, train_metrics, test_metrics, 
                      decision_scores_train, decision_scores_test):
    """Create visualizations for data analysis and model evaluation"""
    log_message("\n=== Creating visualizations ===")
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # 1. Original signal visualization (sample from each class)
    plt.figure(figsize=(15, 6))
    normal_idx = np.where(y_binary == 0)[0][0]
    anomaly_idx = np.where(y_binary == 1)[0][0]
    
    plt.subplot(2, 1, 1)
    plt.plot(X[normal_idx, :1000])
    plt.title(f'Normal Sample (First 1000 points), Label Value: {y[normal_idx]:.4f}')
    plt.xlabel('Time Point')
    plt.ylabel('Amplitude')
    
    plt.subplot(2, 1, 2)
    plt.plot(X[anomaly_idx, :1000], color='red')
    plt.title(f'Anomaly Sample (First 1000 points), Label Value: {y[anomaly_idx]:.4f}')
    plt.xlabel('Time Point')
    plt.ylabel('Amplitude')
    
    plt.tight_layout()
    plt.savefig('figures/signal_samples.png')
    
    # 2. Feature distributions
    plt.figure(figsize=(15, 10))
    for i in range(min(12, features.shape[1])):
        plt.subplot(3, 4, i+1)
        sns.histplot(features[y_binary == 0, i], color='blue', alpha=0.5, label='Normal', kde=True)
        sns.histplot(features[y_binary == 1, i], color='red', alpha=0.5, label='Anomaly', kde=True)
        plt.title(f'Feature {i+1}')
        if i == 0:
            plt.legend()
    
    plt.tight_layout()
    plt.savefig('figures/feature_distributions.png')
    
    # 3. Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.heatmap(train_metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Training Set Confusion Matrix')
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    
    sns.heatmap(test_metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('Test Set Confusion Matrix')
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    
    plt.tight_layout()
    plt.savefig('figures/confusion_matrices.png')
    
    # 4. ROC curves
    plt.figure(figsize=(10, 8))
    
    plt.plot(train_metrics['fpr'], train_metrics['tpr'], 
             label=f'Training ROC (AUC = {train_metrics["roc_auc"]:.4f})')
    plt.plot(test_metrics['fpr'], test_metrics['tpr'], 
             label=f'Test ROC (AUC = {test_metrics["roc_auc"]:.4f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('figures/roc_curves.png')
    
    # 5. Precision-Recall curves
    plt.figure(figsize=(10, 8))
    
    plt.plot(train_metrics['recall_curve'], train_metrics['precision_curve'], 
             label=f'Training PR (AUC = {train_metrics["pr_auc"]:.4f})')
    plt.plot(test_metrics['recall_curve'], test_metrics['precision_curve'], 
             label=f'Test PR (AUC = {test_metrics["pr_auc"]:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('figures/pr_curves.png')
    
    # 6. Decision score distributions
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    sns.histplot(decision_scores_train[y_binary[train_indices] == 0], color='blue', 
                 alpha=0.5, label='Normal', kde=True, bins=50)
    sns.histplot(decision_scores_train[y_binary[train_indices] == 1], color='red', 
                 alpha=0.5, label='Anomaly', kde=True, bins=50)
    plt.title('Training Set Decision Scores')
    plt.xlabel('Decision Score')
    plt.ylabel('Count')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    sns.histplot(decision_scores_test[y_binary[test_indices] == 0], color='blue', 
                 alpha=0.5, label='Normal', kde=True, bins=50)
    sns.histplot(decision_scores_test[y_binary[test_indices] == 1], color='red', 
                 alpha=0.5, label='Anomaly', kde=True, bins=50)
    plt.title('Test Set Decision Scores')
    plt.xlabel('Decision Score')
    plt.ylabel('Count')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('figures/decision_scores.png')
    
    log_message("All visualizations saved to 'figures/' directory")

def main():
    """Main function to run the railway anomaly detection pipeline"""
    start_time = time.time()
    log_message("=== Railway Anomaly Detection Pipeline ===")
    log_message(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. Load and analyze data
    X, y, y_binary = load_and_analyze_data('dataset/X.npy', 'dataset/y.npy')
    
    # 2. Extract features
    features = extract_features(X)
    
    # 3. Split data into training and test sets
    global train_indices, test_indices  # Make these available for visualization
    train_indices, test_indices, y_train, y_test = train_test_split(
        np.arange(len(y_binary)), y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    X_train = features[train_indices]
    X_test = features[test_indices]
    
    # 4. Train model
    model, scaler, y_pred_train, y_pred_test, decision_scores_train, decision_scores_test = \
        train_anomaly_detection_model(X_train, y_train, X_test, y_test)
    
    # 5. Evaluate model
    train_metrics = evaluate_model(y_train, y_pred_train, decision_scores_train, "Training")
    test_metrics = evaluate_model(y_test, y_pred_test, decision_scores_test, "Test")
    
    # 6. Visualize results
    visualize_results(X, y, features, y_binary, train_metrics, test_metrics, 
                     decision_scores_train, decision_scores_test)
    
    # 7. Save model and scaler
    import joblib
    if isinstance(model, IsolationForest):
        model_type = 'isolation_forest'
        model_path = f'results/{model_type}_model.pkl'
        joblib.dump(model, model_path)
    elif isinstance(model, OneClassSVM):
        model_type = 'oneclass_svm'
        model_path = f'results/{model_type}_model.pkl'
        joblib.dump(model, model_path)
    else:  # Autoencoder
        model_type = 'autoencoder'
        model_path = f'results/{model_type}_model.h5'
        model.save(model_path)
    
    joblib.dump(scaler, 'results/feature_scaler.pkl')
    log_message(f"{model_type.replace('_', ' ').title()} model and scaler saved to 'results/' directory")
    
    # 8. Finish
    total_time = time.time() - start_time
    log_message(f"\nTotal execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    log_message("=== Pipeline completed successfully ===")

if __name__ == "__main__":
    main()
