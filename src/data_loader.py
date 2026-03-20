import h5py
import numpy as np
import logging
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import scipy.signal
import pywt

class DataLoader:
    def __init__(self, train_dataset_path, test_dataset_path=None, data_percentage=1.0, 
                 stratified=True, samples_per_class=25, combine_am=True, random_state=42):
        """
        Initialize DataLoader with separate train and test datasets
        
        Args:
            train_dataset_path (str): Path to training HDF5 dataset
            test_dataset_path (str): Path to testing HDF5 dataset (if None, will split train_dataset)
            data_percentage (float): Percentage of data to use (0.0 to 1.0)
            stratified (bool): Whether to use stratified sampling
            samples_per_class (int): Number of samples per class to select
            combine_am (bool): Whether to combine AM-related modulations (AM-DSB, AM-SSB, ASK) into one class
            random_state (int): Random seed for reproducibility
        """
        self.train_dataset_path = train_dataset_path
        self.test_dataset_path = test_dataset_path
        self.data_percentage = data_percentage
        self.stratified = stratified
        self.samples_per_class = samples_per_class
        self.combine_am = combine_am
        self.random_state = random_state
        
        # Initialize data containers
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_train_encoded = None
        self.y_test_encoded = None
        self.class_names = None
        self.label_encoder = LabelEncoder()
        
        # Configure logging
        self.logger = logging.getLogger('src.data_loader')
        
    def _group_modulations(self, labels):
        """
        Group AM signals if combine_am is True
        
        Args:
            labels (numpy.ndarray): Original labels
            
        Returns:
            numpy.ndarray: Modified labels with grouped AM signals
        """
        if not self.combine_am:
            return labels
            
        # Create a copy of labels to modify
        new_labels = labels.copy()
        
        # Define AM-related signal types
        am_types = ['AM-DSB', 'AM-SSB', 'ASK']
        
        # Identify AM-related indices
        for i, label in enumerate(new_labels):
            for am_type in am_types:
                if am_type in label:
                    new_labels[i] = 'AM_combined'
                    break
        
        return new_labels
    
    def _process_signal(self, signal):
        """
        Process a single signal with normalization, spectrogram, wavelet, and frequency features
        Args:
            signal (numpy.ndarray): Raw signal data
        Returns:
            numpy.ndarray: Feature vector (espectrograma + wavelet + frecuencia)
        """
        # Ensure signal is a numpy array
        if np.isscalar(signal):
            signal = np.array([signal])
        # Normalize signal
        signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
        # Espectrograma
        f, t, Sxx = scipy.signal.spectrogram(signal.squeeze(), nperseg=64, noverlap=32)
        Sxx = np.abs(Sxx)
        Sxx = (Sxx - np.mean(Sxx)) / (np.std(Sxx) + 1e-8)
        Sxx = Sxx[..., np.newaxis]  # (freq, time, 1)
        # Wavelet features (usamos Daubechies 4, nivel 3)
        coeffs = pywt.wavedec(signal.squeeze(), 'db4', level=3)
        wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
        # Frecuencia: FFT y estadísticas
        fft_vals = np.abs(np.fft.fft(signal.squeeze()))
        fft_vals = fft_vals[:len(fft_vals)//2]  # Solo frecuencias positivas
        fft_stats = np.array([
            np.mean(fft_vals),
            np.std(fft_vals),
            np.max(fft_vals),
            np.median(fft_vals),
            np.sum(fft_vals > 0.5 * np.max(fft_vals)),  # Número de picos altos
            np.sum(fft_vals),
        ])
        # Concatenar todo en un solo vector de features
        # Aplanar espectrograma
        spec_flat = Sxx.flatten()
        features = np.concatenate([spec_flat, wavelet_feats, fft_stats])
        return features
    
    def _load_from_hdf5(self, file_path):
        """
        Load data from an HDF5 file
        
        Args:
            file_path (str): Path to HDF5 file
            
        Returns:
            tuple: (X, y) - Features and labels
        """
        self.logger.info(f"Loading data from {file_path}")
        
        try:
            with h5py.File(file_path, 'r') as f:
                # Get all keys
                all_keys = list(f.keys())
                self.logger.info(f"Total keys in the HDF5 file: {len(all_keys)}")
                
                # Group keys by signal type
                class_map = {}
                for k in all_keys:
                    # Extract signal type from key
                    if isinstance(k, tuple) or (isinstance(k, str) and ('(' in k)):
                        # Convert string tuple to actual tuple if necessary
                        if isinstance(k, str):
                            import ast
                            try:
                                k_tuple = ast.literal_eval(k)
                            except:
                                self.logger.warning(f"Could not parse key: {k}")
                                continue
                        else:
                            k_tuple = k
                        signal_type = f"{k_tuple[0]}_{k_tuple[1]}"
                    else:
                        signal_type = k
                        
                    if signal_type not in class_map:
                        class_map[signal_type] = []
                        
                    class_map[signal_type].append(k)
                
                # Select samples per class
                X_selected = []
                y_selected = []
                
                for signal_type, key_list in class_map.items():
                    # Select up to samples_per_class samples per class
                    if len(key_list) > 0:
                        # Use deterministic random selection
                        np.random.seed(self.random_state)
                        selected_keys = np.random.choice(
                            key_list, 
                            size=min(len(key_list), self.samples_per_class), 
                            replace=False
                        )
                        
                        for k in selected_keys:
                            signal = f[k][()]
                            processed_signal = self._process_signal(signal)
                            X_selected.append(processed_signal)
                            y_selected.append(signal_type)
                
                X = np.array(X_selected)
                y = np.array(y_selected)
                
                # Group AM signals if requested
                y = self._group_modulations(y)
                
                # Log class distribution
                unique, counts = np.unique(y, return_counts=True)
                self.logger.info(f"Class distribution: {dict(zip(unique, counts))}")
                
                return X, y
                
        except Exception as e:
            self.logger.error(f"Error loading dataset: {str(e)}")
            raise
    
    def load_data(self):
        """
        Load and preprocess data from HDF5 files
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test)
        """
        # Load training data
        X, y = self._load_from_hdf5(self.train_dataset_path)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.class_names = self.label_encoder.classes_
        
        if self.test_dataset_path is not None:
            # Load separate test data
            X_test, y_test = self._load_from_hdf5(self.test_dataset_path)
            
            # Transform test labels using the same encoder
            y_test_encoded = self.label_encoder.transform(y_test)
            
            # Store data
            self.X_train, self.y_train = X, y
            self.X_test, self.y_test = X_test, y_test
            self.y_train_encoded = y_encoded
            self.y_test_encoded = y_test_encoded
            
        else:
            # Split data into train and test sets
            self.logger.info("Splitting data into train and test sets")
            X_train, X_test, y_train_encoded, y_test_encoded = train_test_split(
                X, y_encoded,
                test_size=0.2,
                random_state=self.random_state,
                stratify=y_encoded if self.stratified else None
            )
            
            # Get original labels
            y_train = self.label_encoder.inverse_transform(y_train_encoded)
            y_test = self.label_encoder.inverse_transform(y_test_encoded)
            
            # Store data
            self.X_train, self.y_train = X_train, y_train
            self.X_test, self.y_test = X_test, y_test
            self.y_train_encoded = y_train_encoded
            self.y_test_encoded = y_test_encoded
        
        self.logger.info(f"X_train shape: {self.X_train.shape}")
        self.logger.info(f"X_test shape: {self.X_test.shape}")
        self.logger.info(f"Number of classes: {len(self.class_names)}")
        self.logger.info(f"Class names: {self.class_names}")
        
        return self.X_train, self.X_test, self.y_train_encoded, self.y_test_encoded
    
    def get_class_names(self):
        """
        Get list of class names
        
        Returns:
            list: Class names
        """
        return self.class_names