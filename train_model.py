import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2, EfficientNetB0
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from datetime import datetime
import argparse

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class PlantDiseaseTrainer:
    def __init__(self, data_dir='Plant_Disease_Dataset', img_size=(128, 128), batch_size=32):
        """
        Initialize the Plant Disease Trainer
        
        Args:
            data_dir (str): Path to dataset directory
            img_size (tuple): Input image size (height, width)
            batch_size (int): Batch size for training
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_classes = 0
        self.class_names = []
        self.model = None
        self.history = None
        
        # Create necessary directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        
        print("🌱 Plant Disease Recognition - Model Trainer")
        print("=" * 50)
        
    def prepare_data(self, validation_split=0.2, test_split=0.1):
        """Prepare and preprocess the dataset"""
        print("\n📁 Preparing dataset...")
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=validation_split + test_split
        )
        
        # Only rescaling for validation/test
        val_test_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split / (validation_split + test_split)
        )
        
        # Training data
        self.train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True,
            seed=42
        )
        
        # Validation data
        self.val_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False,
            seed=42
        )
        
        # Store class information
        self.num_classes = self.train_generator.num_classes
        self.class_names = list(self.train_generator.class_indices.keys())
        
        print(f"✅ Dataset prepared successfully!")
        print(f"   📊 Number of classes: {self.num_classes}")
        print(f"   🏋️ Training samples: {self.train_generator.samples}")
        print(f"   🧪 Validation samples: {self.val_generator.samples}")
        print(f"   📸 Image size: {self.img_size}")
        print(f"   📦 Batch size: {self.batch_size}")
        
        return self.train_generator, self.val_generator
    
    def create_model(self, architecture='custom', pretrained=True, fine_tune=False):
        """
        Create model with different architectures
        
        Args:
            architecture (str): 'custom', 'vgg16', 'resnet50', 'mobilenetv2', 'efficientnet'
            pretrained (bool): Use pretrained weights
            fine_tune (bool): Fine-tune pretrained layers
        """
        print(f"\n🏗️ Building {architecture.upper()} model...")
        
        if architecture == 'custom':
            # Custom CNN architecture
            model = keras.Sequential([
                # First Convolutional Block
                layers.Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 3)),
                layers.BatchNormalization(),
                layers.MaxPooling2D(2, 2),
                layers.Dropout(0.25),
                
                # Second Convolutional Block
                layers.Conv2D(64, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling2D(2, 2),
                layers.Dropout(0.25),
                
                # Third Convolutional Block
                layers.Conv2D(128, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling2D(2, 2),
                layers.Dropout(0.25),
                
                # Fourth Convolutional Block
                layers.Conv2D(256, (3, 3), activation='relu'),
                layers.BatchNormalization(),
                layers.MaxPooling2D(2, 2),
                layers.Dropout(0.25),
                
                # Classifier
                layers.GlobalAveragePooling2D(),
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(256, activation='relu'),
                layers.Dropout(0.3),
                layers.Dense(self.num_classes, activation='softmax')
            ])
            
        else:
            # Transfer Learning Models
            input_shape = (*self.img_size, 3)
            
            if architecture == 'vgg16':
                base_model = VGG16(weights='imagenet' if pretrained else None, 
                                  include_top=False, input_shape=input_shape)
            elif architecture == 'resnet50':
                base_model = ResNet50(weights='imagenet' if pretrained else None, 
                                     include_top=False, input_shape=input_shape)
            elif architecture == 'mobilenetv2':
                base_model = MobileNetV2(weights='imagenet' if pretrained else None, 
                                        include_top=False, input_shape=input_shape)
            elif architecture == 'efficientnet':
                base_model = EfficientNetB0(weights='imagenet' if pretrained else None, 
                                           include_top=False, input_shape=input_shape)
            else:
                raise ValueError(f"Unsupported architecture: {architecture}")
            
            # Freeze base model layers initially
            base_model.trainable = fine_tune
            
            # Add custom classifier
            model = keras.Sequential([
                base_model,
                layers.GlobalAveragePooling2D(),
                layers.BatchNormalization(),
                layers.Dropout(0.5),
                layers.Dense(512, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(self.num_classes, activation='softmax')
            ])
        
        self.model = model
        print(f"✅ {architecture.upper()} model created successfully!")
        print(f"   📊 Total parameters: {model.count_params():,}")
        
        return model
    
    def compile_model(self, learning_rate=0.001, optimizer='adam'):
        """Compile the model with specified optimizer and learning rate"""
        print(f"\n⚙️ Compiling model with {optimizer.upper()} optimizer (lr={learning_rate})...")
        
        if optimizer.lower() == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer.lower() == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer.lower() == 'rmsprop':
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer}")
        
        self.model.compile(
            optimizer=opt,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_3_accuracy']
        )
        
        print("✅ Model compiled successfully!")
        
    def train_model(self, epochs=50, save_best=True, early_stopping=True):
        """Train the model with callbacks"""
        print(f"\n🚀 Starting training for {epochs} epochs...")
        
        # Callbacks
        callbacks = []
        
        # Model checkpoint
        if save_best:
            checkpoint = ModelCheckpoint(
                'models/best_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
            callbacks.append(checkpoint)
        
        # Early stopping
        if early_stopping:
            early_stop = EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stop)
        
        # Reduce learning rate on plateau
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        callbacks.append(reduce_lr)
        
        # Calculate steps
        steps_per_epoch = self.train_generator.samples // self.batch_size
        validation_steps = self.val_generator.samples // self.batch_size
        
        # Train the model
        self.history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            steps_per_epoch=steps_per_epoch,
            validation_steps=validation_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        print("✅ Training completed successfully!")
        return self.history
    
    def save_model(self, model_name=None):
        """Save the trained model in multiple formats"""
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"plant_disease_model_{timestamp}"
        
        print(f"\n💾 Saving model as '{model_name}'...")
        
        # Save in Keras format
        keras_path = f"models/{model_name}.keras"
        self.model.save(keras_path)
        print(f"   ✅ Keras format: {keras_path}")
        
        # Save in H5 format (for compatibility)
        try:
            h5_path = f"models/{model_name}.h5"
            self.model.save(h5_path)
            print(f"   ✅ H5 format: {h5_path}")
        except Exception as e:
            print(f"   ⚠️ H5 format failed: {e}")
        
        # Save class names
        class_names_path = f"models/{model_name}_classes.json"
        with open(class_names_path, 'w') as f:
            json.dump(self.class_names, f, indent=2)
        print(f"   ✅ Class names: {class_names_path}")
        
        # Save training history
        if self.history:
            history_path = f"models/{model_name}_history.json"
            history_dict = {key: [float(val) for val in values] 
                          for key, values in self.history.history.items()}
            with open(history_path, 'w') as f:
                json.dump(history_dict, f, indent=2)
            print(f"   ✅ Training history: {history_path}")
        
        # Copy to main directory for immediate use
        try:
            import shutil
            shutil.copy2(keras_path, "trained_model.keras")
            print(f"   ✅ Copied to main directory: trained_model.keras")
        except Exception as e:
            print(f"   ⚠️ Copy to main directory failed: {e}")
        
        return keras_path
    
    def plot_training_history(self, save_plot=True):
        """Plot training history"""
        if not self.history:
            print("❌ No training history available!")
            return
        
        print("\n📊 Generating training plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training Accuracy', color='blue')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation Accuracy', color='red')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Training Loss', color='blue')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation Loss', color='red')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Top-3 Accuracy (if available)
        if 'top_3_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_3_accuracy'], label='Training Top-3', color='blue')
            axes[1, 0].plot(self.history.history['val_top_3_accuracy'], label='Validation Top-3', color='red')
            axes[1, 0].set_title('Top-3 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Top-3 Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning Rate (if available)
        if hasattr(self.model.optimizer, 'learning_rate'):
            lr_values = [float(self.model.optimizer.learning_rate) for _ in range(len(self.history.history['loss']))]
            axes[1, 1].plot(lr_values, label='Learning Rate', color='green')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_plot:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plot_path = f"plots/training_history_{timestamp}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"✅ Training plot saved: {plot_path}")
        
        plt.show()
    
    def evaluate_model(self, test_generator=None):
        """Evaluate the model performance"""
        print("\n📈 Evaluating model performance...")
        
        if test_generator is None:
            test_generator = self.val_generator
        
        # Evaluate
        results = self.model.evaluate(test_generator, verbose=1)
        print(f"✅ Test Loss: {results[0]:.4f}")
        print(f"✅ Test Accuracy: {results[1]:.4f}")
        if len(results) > 2:
            print(f"✅ Test Top-3 Accuracy: {results[2]:.4f}")
        
        return results

def main():
    parser = argparse.ArgumentParser(description='Train Plant Disease Recognition Model')
    parser.add_argument('--data_dir', default='Plant_Disease_Dataset', help='Path to dataset directory')
    parser.add_argument('--architecture', default='custom', choices=['custom', 'vgg16', 'resnet50', 'mobilenetv2', 'efficientnet'], help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--img_size', type=int, default=128, help='Image size (square)')
    parser.add_argument('--optimizer', default='adam', choices=['adam', 'sgd', 'rmsprop'], help='Optimizer')
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained weights')
    parser.add_argument('--fine_tune', action='store_true', help='Fine-tune pretrained layers')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = PlantDiseaseTrainer(
        data_dir=args.data_dir,
        img_size=(args.img_size, args.img_size),
        batch_size=args.batch_size
    )
    
    try:
        # Prepare data
        train_gen, val_gen = trainer.prepare_data()
        
        # Create model
        model = trainer.create_model(
            architecture=args.architecture,
            pretrained=args.pretrained,
            fine_tune=args.fine_tune
        )
        
        # Compile model
        trainer.compile_model(
            learning_rate=args.learning_rate,
            optimizer=args.optimizer
        )
        
        # Print model summary
        print("\n🏗️ Model Architecture:")
        model.summary()
        
        # Train model
        history = trainer.train_model(epochs=args.epochs)
        
        # Evaluate model
        trainer.evaluate_model()
        
        # Save model
        model_path = trainer.save_model()
        
        # Plot training history
        trainer.plot_training_history()
        
        print(f"\n🎉 Training completed successfully!")
        print(f"📁 Model saved at: {model_path}")
        print(f"🚀 You can now use the trained model in your Streamlit app!")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user!")
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        raise

if __name__ == "__main__":
    main()