#!/usr/bin/env python3
"""
Quick Training Script for Plant Disease Recognition
==================================================

This script provides a simple way to train a plant disease recognition model
with sensible defaults. Perfect for getting started quickly!

Usage:
    python quick_train.py                    # Train with default settings
    python quick_train.py --epochs 30        # Train for 30 epochs
    python quick_train.py --architecture vgg16 --pretrained  # Use VGG16 with pretrained weights
"""

import os
import sys
from train_model import PlantDiseaseTrainer

def quick_train(epochs=25, architecture='custom', pretrained=False, batch_size=32):
    """
    Quick training function with sensible defaults
    
    Args:
        epochs (int): Number of epochs to train
        architecture (str): Model architecture
        pretrained (bool): Use pretrained weights
        batch_size (int): Batch size
    """
    
    print("🚀 Quick Plant Disease Model Training")
    print("=" * 50)
    print(f"⚙️ Configuration:")
    print(f"   📊 Architecture: {architecture}")
    print(f"   🔄 Epochs: {epochs}")
    print(f"   📦 Batch size: {batch_size}")
    print(f"   🎯 Pretrained: {pretrained}")
    print("=" * 50)
    
    # Check if dataset exists
    if not os.path.exists('Plant_Disease_Dataset'):
        print("❌ Error: 'Plant_Disease_Dataset' directory not found!")
        print("   Please ensure your dataset is in the 'Plant_Disease_Dataset' folder.")
        return False
    
    try:
        # Initialize trainer
        trainer = PlantDiseaseTrainer(
            data_dir='Plant_Disease_Dataset',
            img_size=(128, 128),
            batch_size=batch_size
        )
        
        # Prepare data
        print("\n📁 Loading dataset...")
        train_gen, val_gen = trainer.prepare_data()
        
        # Create model
        print(f"\n🏗️ Creating {architecture} model...")
        model = trainer.create_model(
            architecture=architecture,
            pretrained=pretrained,
            fine_tune=False
        )
        
        # Compile model
        trainer.compile_model(learning_rate=0.001, optimizer='adam')
        
        # Show model summary
        print("\n📊 Model Summary:")
        print("-" * 50)
        model.summary()
        
        # Confirm training
        print(f"\n🚀 Ready to start training!")
        print(f"   💾 This will train for {epochs} epochs")
        print(f"   ⏱️ Estimated time: {epochs * 2} - {epochs * 5} minutes")
        
        if input("\n   Continue? (y/n): ").lower().strip() != 'y':
            print("Training cancelled.")
            return False
        
        # Train model
        print(f"\n🔥 Starting training...")
        history = trainer.train_model(epochs=epochs)
        
        # Evaluate model
        print(f"\n📈 Evaluating model...")
        trainer.evaluate_model()
        
        # Save model
        print(f"\n💾 Saving model...")
        model_path = trainer.save_model()
        
        # Plot results
        try:
            trainer.plot_training_history()
        except:
            print("⚠️ Could not generate plots (matplotlib may not be available)")
        
        print(f"\n🎉 Training completed successfully!")
        print(f"✅ Model saved at: {model_path}")
        print(f"✅ Main model updated: trained_model.keras")
        print(f"🚀 You can now use your trained model in the Streamlit app!")
        
        return True
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user!")
        return False
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        print(f"📝 Please check that:")
        print(f"   • TensorFlow is installed: pip install tensorflow")
        print(f"   • Dataset is in 'Plant_Disease_Dataset' folder")
        print(f"   • You have enough disk space and memory")
        return False

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Quick Plant Disease Model Training')
    parser.add_argument('--epochs', type=int, default=25, help='Number of epochs (default: 25)')
    parser.add_argument('--architecture', default='custom', 
                       choices=['custom', 'vgg16', 'resnet50', 'mobilenetv2', 'efficientnet'],
                       help='Model architecture (default: custom)')
    parser.add_argument('--pretrained', action='store_true', help='Use pretrained weights')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size (default: 32)')
    
    args = parser.parse_args()
    
    # Run quick training
    success = quick_train(
        epochs=args.epochs,
        architecture=args.architecture,
        pretrained=args.pretrained,
        batch_size=args.batch_size
    )
    
    if success:
        print("\n🌟 Training completed successfully!")
        print("🔥 Your model is ready to use!")
    else:
        print("\n💥 Training failed!")
        sys.exit(1)