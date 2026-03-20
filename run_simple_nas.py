"""
Script to run a simple version of Neural Architecture Search
"""
import os
import sys
import argparse
import logging
import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
import keras_tuner as kt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from src.data_loader import EnhancedDataLoader
except ImportError as e:
    print(f"Error importando módulos: {str(e)}")
    sys.exit(1)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Simple Neural Architecture Search for Radar Signal Classification')
    
    parser.add_argument('--dataset', type=str, required=True,
                        help='Path to HDF5 dataset')
    parser.add_argument('--samples', type=int, default=5000,
                        help='Samples per class')
    parser.add_argument('--combine_am', action='store_true',
                        help='Combine AM signals')
    parser.add_argument('--trials', type=int, default=10,
                        help='Number of trials')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Max epochs per trial')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    
    return parser.parse_args()

def main():
    """Main function"""
    # Parse arguments
    args = parse_arguments()
    
    # Create necessary directories
    os.makedirs("results/nas", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    
    # Configurar logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('results/logs/simple_nas.log')
        ]
    )
    
    logger = logging.getLogger('simple_nas')
    
    # Log arguments
    logger.info("Simple Neural Architecture Search")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Samples per class: {args.samples}")
    logger.info(f"Combine AM: {args.combine_am}")
    logger.info(f"Trials: {args.trials}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    
    # Initialize data loader
    logger.info("Initializing data loader...")
    data_loader = EnhancedDataLoader(
        train_dataset_path=args.dataset,
        test_dataset_path=None,
        data_percentage=1.0,
        samples_per_class=args.samples,
        combine_am=args.combine_am,
        extract_frequency_features=True,
        use_wavelet=True
    )
    
    # Load data
    logger.info("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = data_loader.load_data()
    
    # Get class names
    class_names = data_loader.get_class_names()
    num_classes = len(class_names)
    
    # Log dimensions
    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Class names: {class_names}")
    
    # Create tuner
    logger.info("Creating tuner...")
    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=args.trials,
        executions_per_trial=1,
        directory='results/nas',
        project_name='simple_nas',
        seed=42,
        overwrite=True
    )
    
    # Define hyperparameters for model builder
    tuner.search_space_summary()
    
    # Create callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    # Search for best model
    logger.info(f"Starting search with {args.trials} trials...")
    start_time = time.time()
    
    tuner.search(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    search_time = time.time() - start_time
    logger.info(f"Search completed in {search_time:.2f} seconds")
    
    # Get best models
    best_hp = tuner.get_best_hyperparameters(1)[0]
    logger.info("Best hyperparameters:")
    for param, value in best_hp.values.items():
        logger.info(f"  {param}: {value}")
    
    # Build and train best model
    logger.info("Training best model...")
    best_model = tuner.hypermodel.build(best_hp)
    
    best_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate best model
    logger.info("Evaluating best model...")
    test_loss, test_accuracy = best_model.evaluate(X_test, y_test)
    logger.info(f"Test accuracy: {test_accuracy:.4f}")
    logger.info(f"Test loss: {test_loss:.4f}")
    
    # Save best model
    best_model.save('results/nas/best_simple_model.h5')
    logger.info("Best model saved to results/nas/best_simple_model.h5")
    
    return 0

def build_model(hp):
    """
    Build model with hyperparameters
    
    Args:
        hp (kt.HyperParameters): Hyperparameters object
        
    Returns:
        keras.Model: Compiled model
    """
    # Input shape from global variables (will be set during search)
    global input_shape, num_classes
    
    # Get input dimensions
    height, width, channels = input_shape
    
    # Determine if we can use pooling
    use_pooling = height >= 2 and width >= 2
    
    # Input layer
    inputs = keras.layers.Input(shape=input_shape)
    
    # Preprocessing
    x = inputs
    
    # Gaussian noise
    noise_level = hp.Float("noise_level", min_value=0.05, max_value=0.2, step=0.05)
    x = keras.layers.GaussianNoise(noise_level)(x)
    
    # First convolution with variable filters and kernel size
    filters_1 = hp.Int("filters_1", min_value=16, max_value=64, step=16)
    kernel_size_1 = hp.Choice("kernel_size_1", values=[3, 5])
    
    # Make sure kernel size doesn't exceed input dimensions
    kernel_size_1 = min(kernel_size_1, height, width)
    
    x = keras.layers.Conv2D(
        filters=filters_1,
        kernel_size=(kernel_size_1, kernel_size_1),
        padding='same',
        kernel_initializer='he_normal'
    )(x)
    
    # Batch normalization
    if hp.Boolean("use_batch_norm_1", default=True):
        x = keras.layers.BatchNormalization()(x)
    
    # Activation
    activation = hp.Choice("activation", values=["relu", "elu", "swish"])
    if activation == "relu":
        x = keras.layers.Activation('relu')(x)
    elif activation == "elu":
        x = keras.layers.Activation('elu')(x)
    else:  # swish
        x = keras.layers.Activation(tf.nn.swish)(x)
    
    # Pooling only if dimensions allow
    if use_pooling:
        if hp.Choice("pooling_type_1", values=["max", "avg"]) == "max":
            x = keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        else:
            x = keras.layers.AveragePooling2D(pool_size=(2, 2))(x)
        
        # Keep track of current dimensions
        current_height, current_width = height // 2, width // 2
    else:
        current_height, current_width = height, width
    
    # Second convolution with variable filters
    filters_2 = hp.Int("filters_2", min_value=32, max_value=128, step=32)
    kernel_size_2 = hp.Choice("kernel_size_2", values=[3, 5])
    
    # Make sure kernel size doesn't exceed current dimensions
    kernel_size_2 = min(kernel_size_2, current_height, current_width)
    
    x = keras.layers.Conv2D(
        filters=filters_2,
        kernel_size=(kernel_size_2, kernel_size_2),
        padding='same',
        kernel_initializer='he_normal'
    )(x)
    
    # Batch normalization
    if hp.Boolean("use_batch_norm_2", default=True):
        x = keras.layers.BatchNormalization()(x)
    
    # Activation
    if activation == "relu":
        x = keras.layers.Activation('relu')(x)
    elif activation == "elu":
        x = keras.layers.Activation('elu')(x)
    else:  # swish
        x = keras.layers.Activation(tf.nn.swish)(x)
    
    # Pooling only if dimensions allow
    if use_pooling and current_height >= 2 and current_width >= 2:
        if hp.Choice("pooling_type_2", values=["max", "avg"]) == "max":
            x = keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
        else:
            x = keras.layers.AveragePooling2D(pool_size=(2, 2))(x)
    
    # Global pooling
    if hp.Choice("global_pooling", values=["max", "avg"]) == "max":
        x = keras.layers.GlobalMaxPooling2D()(x)
    else:
        x = keras.layers.GlobalAveragePooling2D()(x)
    
    # Dense layers
    use_second_dense = hp.Boolean("use_second_dense", default=False)
    
    # First dense layer
    units_1 = hp.Int("units_1", min_value=64, max_value=256, step=64)
    x = keras.layers.Dense(units_1, activation=activation)(x)
    
    # Dropout
    dropout_rate = hp.Float("dropout_rate", min_value=0.2, max_value=0.5, step=0.1)
    x = keras.layers.Dropout(dropout_rate)(x)
    
    # Optional second dense layer
    if use_second_dense:
        units_2 = hp.Int("units_2", min_value=32, max_value=128, step=32)
        x = keras.layers.Dense(units_2, activation=activation)(x)
        x = keras.layers.Dropout(dropout_rate/2)(x)
    
    # Output layer
    outputs = keras.layers.Dense(num_classes, activation='softmax')(x)
    
    # Create model
    model = keras.Model(inputs=inputs, outputs=outputs)
    
    # Optimizer
    optimizer_type = hp.Choice("optimizer", values=["adam", "rmsprop"])
    learning_rate = hp.Float("learning_rate", min_value=1e-4, max_value=1e-2, sampling="log")
    
    if optimizer_type == "adam":
        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    else:
        optimizer = keras.optimizers.RMSprop(learning_rate=learning_rate)
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    """Main function"""
    # Parse arguments
    args = parse_arguments()
    
    # Create necessary directories
    os.makedirs("results/nas", exist_ok=True)
    os.makedirs("results/logs", exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('results/logs/simple_nas.log')
        ]
    )
    
    logger = logging.getLogger('simple_nas')
    
    # Log arguments
    logger.info("Simple Neural Architecture Search")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Samples per class: {args.samples}")
    logger.info(f"Combine AM: {args.combine_am}")
    logger.info(f"Trials: {args.trials}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    
    # Initialize data loader
    logger.info("Initializing data loader...")
    data_loader = EnhancedDataLoader(
        train_dataset_path=args.dataset,
        test_dataset_path=None,
        data_percentage=1.0,
        samples_per_class=args.samples,
        combine_am=args.combine_am,
        extract_frequency_features=True,
        use_wavelet=True
    )
    
    # Load data
    logger.info("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = data_loader.load_data()
    
    # Get class names
    class_names = data_loader.get_class_names()
    
    # Set global variables for model builder
    global input_shape, num_classes
    input_shape = X_train.shape[1:]
    num_classes = len(class_names)
    
    # Log dimensions
    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Class names: {class_names}")
    
    # Create tuner
    logger.info("Creating tuner...")
    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=args.trials,
        executions_per_trial=1,
        directory='results/nas',
        project_name='simple_nas',
        seed=42,
        overwrite=True
    )
    
    # Define hyperparameters for model builder
    tuner.search_space_summary()
    
    # Create callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-6
        )
    ]
    
    # Search for best model
    logger.info(f"Starting search with {args.trials} trials...")
    start_time = time.time()
    
    tuner.search(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    search_time = time.time() - start_time
    logger.info(f"Search completed in {search_time:.2f} seconds")
    
    # Get best models
    best_hp = tuner.get_best_hyperparameters(1)[0]
    logger.info("Best hyperparameters:")
    for param, value in best_hp.values.items():
        logger.info(f"  {param}: {value}")
    
    # Build and train best model
    logger.info("Training best model...")
    best_model = tuner.hypermodel.build(best_hp)
    
    best_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate best model
    logger.info("Evaluating best model...")
    test_loss, test_accuracy = best_model.evaluate(X_test, y_test)
    logger.info(f"Test accuracy: {test_accuracy:.4f}")
    logger.info(f"Test loss: {test_loss:.4f}")
    
    # Save best model
    best_model.save('results/nas/best_simple_model.h5')
    logger.info("Best model saved to results/nas/best_simple_model.h5")
    
    return 0

if __name__ == "__main__":
    # Global variables for model builder
    input_shape = None
    num_classes = None
    
    sys.exit(main())