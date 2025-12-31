import torch
import numpy as np
import cv2
import os
import argparse
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
import torchvision

from configs.detection_config import Config
from algorigm.models.Multitask_model.multi_task_model import create_multi_task_model
from algorigm.utils.enhancement_utils import ImageEnhancer


class MultiTaskInferencer:
    """Multi-task model inference engine"""
    
    def __init__(self, model_path, mode='both', output_dir=None):
        """
        Initialize the inference engine
        
        Args:
            model_path: Path to the model
            mode: Inference mode 'detection_only', 'enhancement_only', 'both'
        """
        self.config = Config
        self.mode = mode
        self.output_dir = output_dir
        
        # Load model
        self.model = self.load_model(model_path)
        
        # Set inference mode
        if mode == 'both':
            self.model.set_return_enhanced(True)
        else:
            self.model.set_return_enhanced(False)
        
        print(f"Multi-task inference engine initialized, mode: {mode}")
    
    def load_model(self, model_path):
        """Load model"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Create multi-task model
        model = create_multi_task_model(
            use_simple_enhancement=Config.USE_SIMPLE_ENHANCEMENT_HEAD
        )
        
        # Load checkpoint - critical modification: add weights_only=False
        checkpoint = torch.load(model_path, map_location=Config.DEVICE, weights_only=False)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(Config.DEVICE)
        model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Model device: {Config.DEVICE}")
        
        return model
    
    def preprocess_image(self, image_path):
        """Preprocess image"""
        # Read image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert("RGB")
        else:
            # If already PIL image
            image = image_path
        
        # Convert to Tensor and normalize
        transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(),
        ])
        image_tensor = transform(image)
        
        return image, image_tensor
    
    def inference_single(self, image_path, confidence_threshold=0.5):
        """Single image inference"""
        # Preprocessing
        image, image_tensor = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(Config.DEVICE)  # Remove unsqueeze(0), keep [C, H, W]
        
        with torch.no_grad():
            if self.mode == 'both':
                # Perform both detection and enhancement
                detections, enhanced_image = self.model([image_tensor])  # Pass [C, H, W] tensor list
                detection = detections[0]
                enhanced_image = enhanced_image[0]
                
                # Filter low confidence detections
                keep_indices = detection['scores'] > confidence_threshold
                boxes = detection['boxes'][keep_indices].cpu().numpy()
                scores = detection['scores'][keep_indices].cpu().numpy()
                labels = detection['labels'][keep_indices].cpu().numpy()
                
                return {
                    'image': image,
                    'enhanced_image': enhanced_image,
                    'detections': {
                        'boxes': boxes,
                        'scores': scores,
                        'labels': labels
                    }
                }
                
            elif self.mode == 'detection_only':
                # Detection only
                detections = self.model([image_tensor])  # Pass [C, H, W] tensor list
                detection = detections[0]
                
                # Filter low confidence detections
                keep_indices = detection['scores'] > confidence_threshold
                boxes = detection['boxes'][keep_indices].cpu().numpy()
                scores = detection['scores'][keep_indices].cpu().numpy()
                labels = detection['labels'][keep_indices].cpu().numpy()
                
                return {
                    'image': image,
                    'detections': {
                        'boxes': boxes,
                        'scores': scores,
                        'labels': labels
                    }
                }
                
            else:  # 'enhancement_only'
                # Enhancement only
                _, enhanced_image = self.model([image_tensor])  # Pass [C, H, W] tensor list
                enhanced_image = enhanced_image[0]
                
                return {
                    'image': image,
                    'enhanced_image': enhanced_image
                }
    
    def inference_batch(self, image_paths, confidence_threshold=0.5):
        """Batch inference"""
        results = []
        
        for image_path in image_paths:
            print(f"Processing: {os.path.basename(image_path)}")
            try:
                result = self.inference_single(image_path, confidence_threshold)
                results.append({
                    'image_path': image_path,
                    'result': result
                })
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
        
        return results
    
    def visualize_result(self, result, save_path=None, show=True):
        """Visualize inference results"""
        image = result['image']
        
        if self.mode == 'both':
            # Create 2x2 subplot
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # Original image
            original_img = np.array(image)
            axes[0, 0].imshow(original_img)
            axes[0, 0].set_title("Original Image", fontsize=14, fontweight='bold')
            axes[0, 0].axis('off')
            
            # Enhanced image
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            axes[0, 1].imshow(enhanced_img)
            axes[0, 1].set_title("Enhanced Image", fontsize=14, fontweight='bold')
            axes[0, 1].axis('off')
            
            # Original image + detection results
            axes[1, 0].imshow(original_img)
            detections = result['detections']
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='red', facecolor='none')
                    axes[1, 0].add_patch(rect)
                    if label < len(Config.CLASS_NAMES):
                        text = f"{Config.CLASS_NAMES[label]}: {score:.2f}"
                        axes[1, 0].text(x1, y1, text, 
                                       bbox=dict(facecolor='red', alpha=0.5), fontsize=8)
            axes[1, 0].set_title("Original + Detection", fontsize=14, fontweight='bold')
            axes[1, 0].axis('off')
            
            # Enhanced image + detection results
            axes[1, 1].imshow(enhanced_img)
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='blue', facecolor='none')
                    axes[1, 1].add_patch(rect)
                    if label < len(Config.CLASS_NAMES):
                        text = f"{Config.CLASS_NAMES[label]}: {score:.2f}"
                        axes[1, 1].text(x1, y1, text, 
                                       bbox=dict(facecolor='blue', alpha=0.5), fontsize=8)
            axes[1, 1].set_title("Enhanced + Detection", fontsize=14, fontweight='bold')
            axes[1, 1].axis('off')
            
            plt.suptitle("Multi-task Model Inference Results", fontsize=16, fontweight='bold', y=0.98)
            
        elif self.mode == 'detection_only':
            # Create 1x2 subplot
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            
            # Original image
            original_img = np.array(image)
            axes[0].imshow(original_img)
            axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
            axes[0].axis('off')
            
            # Detection results
            axes[1].imshow(original_img)
            detections = result['detections']
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                if score > 0.5:
                    x1, y1, x2, y2 = box
                    rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                                       linewidth=2, edgecolor='red', facecolor='none')
                    axes[1].add_patch(rect)
                    if label < len(Config.CLASS_NAMES):
                        text = f"{Config.CLASS_NAMES[label]}: {score:.2f}"
                        axes[1].text(x1, y1, text, 
                                   bbox=dict(facecolor='red', alpha=0.5), fontsize=8)
            axes[1].set_title("Detection Results", fontsize=14, fontweight='bold')
            axes[1].axis('off')
            
            plt.suptitle("Detection Model Inference Results", fontsize=16, fontweight='bold', y=0.98)
            
        else:  # 'enhancement_only'
            # Create 1x2 subplot
            fig, axes = plt.subplots(1, 2, figsize=(16, 8))
            
            # Original image
            original_img = np.array(image)
            axes[0].imshow(original_img)
            axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
            axes[0].axis('off')
            
            # Enhanced image
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            axes[1].imshow(enhanced_img)
            axes[1].set_title("Enhanced Image", fontsize=14, fontweight='bold')
            axes[1].axis('off')
            
            plt.suptitle("Enhancement Model Inference Results", fontsize=16, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def save_results(self, result, base_name, output_dir=None):
        """Save inference results"""
        if output_dir is None:
            output_dir = Config.OUTPUT_DIR
        
        # Create output subdirectory
        save_dir = os.path.join(output_dir, f"inference_{base_name}")
        os.makedirs(save_dir, exist_ok=True)
        
        # Save original image
        original_path = os.path.join(save_dir, "original.jpg")
        result['image'].save(original_path)
        
        # Save results to JSON file
        json_path = os.path.join(save_dir, "results.json")
        
        if self.mode == 'both':
            # Save enhanced image
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            enhanced_img = (enhanced_img * 255).astype(np.uint8)
            enhanced_path = os.path.join(save_dir, "enhanced.jpg")
            cv2.imwrite(enhanced_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
            
            # Save detection results
            detections = result['detections']
            detection_data = []
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                detection_data.append({
                    'bbox': box.tolist() if isinstance(box, np.ndarray) else box,
                    'score': float(score),
                    'label': int(label),
                    'class_name': Config.CLASS_NAMES[label] if label < len(Config.CLASS_NAMES) else 'unknown'
                })
            
            # Save JSON
            with open(json_path, 'w') as f:
                json.dump({
                    'mode': 'both',
                    'detections': detection_data,
                    'detection_count': len(detection_data),
                    'image_paths': {
                        'original': original_path,
                        'enhanced': enhanced_path
                    }
                }, f, indent=2)
            
            # Visualize and save
            viz_path = os.path.join(save_dir, "visualization.png")
            self.visualize_result(result, save_path=viz_path, show=False)
            
            print(f"Results saved to: {save_dir}")
            print(f"  Original image: {original_path}")
            print(f"  Enhanced image: {enhanced_path}")
            print(f"  Detection results: {json_path}")
            print(f"  Visualization: {viz_path}")
            
        elif self.mode == 'detection_only':
            # Save detection results
            detections = result['detections']
            detection_data = []
            for box, score, label in zip(detections['boxes'], detections['scores'], detections['labels']):
                detection_data.append({
                    'bbox': box.tolist() if isinstance(box, np.ndarray) else box,
                    'score': float(score),
                    'label': int(label),
                    'class_name': Config.CLASS_NAMES[label] if label < len(Config.CLASS_NAMES) else 'unknown'
                })
            
            # Save JSON
            with open(json_path, 'w') as f:
                json.dump({
                    'mode': 'detection_only',
                    'detections': detection_data,
                    'detection_count': len(detection_data),
                    'image_path': original_path
                }, f, indent=2)
            
            # Visualize and save
            viz_path = os.path.join(save_dir, "visualization.png")
            self.visualize_result(result, save_path=viz_path, show=False)
            
            print(f"Results saved to: {save_dir}")
            print(f"  Original image: {original_path}")
            print(f"  Detection results: {json_path}")
            print(f"  Visualization: {viz_path}")
            
        else:  # 'enhancement_only'
            # Save enhanced image
            enhanced_img = result['enhanced_image'].permute(1, 2, 0).cpu().numpy()
            enhanced_img = (enhanced_img * 255).astype(np.uint8)
            enhanced_path = os.path.join(save_dir, "enhanced.jpg")
            cv2.imwrite(enhanced_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
            
            # Save JSON
            with open(json_path, 'w') as f:
                json.dump({
                    'mode': 'enhancement_only',
                    'image_paths': {
                        'original': original_path,
                        'enhanced': enhanced_path
                    }
                }, f, indent=2)
            
            # Visualize and save
            viz_path = os.path.join(save_dir, "visualization.png")
            self.visualize_result(result, save_path=viz_path, show=False)
            
            print(f"Results saved to: {save_dir}")
            print(f"  Original image: {original_path}")
            print(f"  Enhanced image: {enhanced_path}")
            print(f"  Visualization: {viz_path}")
        
        return save_dir


def main():
    """Main function"""
    
    parser = argparse.ArgumentParser(description='Multi-task Model Inference')
    parser.add_argument('--image', type=str, help='Single image path')
    parser.add_argument('--folder', type=str, help='Image folder path')
    parser.add_argument('--model', type=str, default=Config.MULTI_TASK_BEST_MODEL_PATH,
                       help='Multi-task model path')
    parser.add_argument('--mode', type=str, default='both',
                       choices=['detection_only', 'enhancement_only', 'both'],
                       help='Inference mode')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Detection confidence threshold')
    parser.add_argument('--save', action='store_true',
                       help='Whether to save results')
    parser.add_argument('--show', action='store_true',
                       help='Whether to show results')
    parser.add_argument('--output-dir', type=str, default="results/multi_task_inference",
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Model file {args.model} not found")
        print("Please train the multi-task model first: python multi_task_trainer.py")
        return
    
    # Create inference engine
    inferencer = MultiTaskInferencer(args.model, mode=args.mode)
    
    # Process single image
    if args.image:
        if os.path.exists(args.image):
            print(f"\nProcessing single image: {args.image}")
            result = inferencer.inference_single(args.image, args.threshold)
            
            if args.save:
                base_name = os.path.splitext(os.path.basename(args.image))[0]
                inferencer.save_results(result, base_name, output_dir=args.output_dir)
            
            if args.show:
                inferencer.visualize_result(result, show=True)
        else:
            print(f"Image not found: {args.image}")
    
    # Process folder
    elif args.folder:
        if os.path.exists(args.folder):
            # Get all image files
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            image_paths = []
            for ext in image_extensions:
                image_paths.extend(list(Path(args.folder).glob(f'*{ext}')))
                image_paths.extend(list(Path(args.folder).glob(f'*{ext.upper()}')))
            
            if len(image_paths) == 0:
                print(f"No image files found in {args.folder}")
                return
            
            print(f"Found {len(image_paths)} images")
            
            # Batch processing (limit to first 20)
            image_paths = image_paths[:20]
            image_paths = [str(p) for p in image_paths]  # Convert Path objects to strings
            results = inferencer.inference_batch(image_paths, args.threshold)
            
            # Save results
            if args.save:
                for res in results:
                    base_name = os.path.splitext(os.path.basename(res['image_path']))[0]
                    inferencer.save_results(res['result'], base_name, output_dir=args.output_dir)
            
            # Show results of first image
            if args.show and len(results) > 0:
                inferencer.visualize_result(results[0]['result'], show=True)
        else:
            print(f"Folder not found: {args.folder}")
    
    else:
        print("Please specify --image or --folder parameter")
        print("\nUsage examples:")
        print("  Single image inference: python multi_task_inference.py --image test.jpg")
        print("  Batch image inference: python multi_task_inference.py --folder test_images/")
        print("  Detection only: python multi_task_inference.py --image test.jpg --mode detection_only")
        print("  Enhancement only: python multi_task_inference.py --image test.jpg --mode enhancement_only")
        print("  Save results: python multi_task_inference.py --image test.jpg --save")
        print("  Show results: python multi_task_inference.py --image test.jpg --show")


if __name__ == "__main__":
    main()