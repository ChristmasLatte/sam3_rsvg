import json
import argparse
import os
import numpy as np

def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    Returns:
        iou: float
    """
    # Determine the coordinates of the intersection rectangle
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    # The intersection of two axis-aligned bounding boxes is always an axis-aligned bounding box
    intersection_area = (x_right - x_left) * (y_bottom - y_top)

    # Compute the area of both AABBs
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the interesection area
    iou = intersection_area / float(box1_area + box2_area - intersection_area + 1e-6)
    return iou

def evaluate(args):
    print(f"Loading ground truth from {args.gt_json}...")
    with open(args.gt_json, 'r') as f:
        gt_data = json.load(f)

    # Build Ground Truth Dictionary
    # Key: (image_path, description) -> Value: bbox_xyxy
    gt_dict = {}
    duplicate_count = 0
    for item in gt_data:
        image_path = item['image']
        # Normalize image path if necessary (e.g., ensure absolute path matches)
        # Assuming the paths in both files are consistent or we can match by basename
        
        for obj in item['objects']:
            desc = obj['description']
            bbox = obj['bbox_xyxy']
            
            key = (image_path, desc)
            if key in gt_dict:
                # This technically shouldn't happen for valid REC datasets usually
                # or it implies ambiguity.
                duplicate_count += 1
            gt_dict[key] = bbox

    print(f"Loaded {len(gt_dict)} ground truth samples.")
    if duplicate_count > 0:
        print(f"Warning: Found {duplicate_count} duplicate keys in ground truth.")

    print(f"Loading predictions from {args.pred_json}...")
    with open(args.pred_json, 'r') as f:
        pred_data = json.load(f)

    print(f"Loaded {len(pred_data)} predictions.")

    # Evaluation metrics
    thresholds = [0.3, 0.5, 0.7]
    correct_counts = {t: 0 for t in thresholds}
    total_evaluated = 0
    missing_gt_count = 0

    for pred in pred_data:
        image_path = pred['image_path']
        prompt = pred['text_prompt']
        
        # Try to find ground truth
        key = (image_path, prompt)
        
        if key not in gt_dict:
            # Try to match by basename if full path fails (just in case)
            found = False
            # This part is slow if we do it for every miss, but let's assume paths match for now.
            # If mismatch is high, we can debug.
            missing_gt_count += 1
            continue
            
        gt_bbox = gt_dict[key]
        
        # Get predicted bbox and scores
        pred_bboxes = pred.get('predicted_boxes', [])
        pred_scores = pred.get('scores', [])
        
        if not pred_bboxes:
            iou = 0.0
        else:
            # If multiple boxes exist, select the one with the highest score
            if len(pred_bboxes) > 1 and len(pred_scores) == len(pred_bboxes):
                # Find index of max score
                max_score_idx = pred_scores.index(max(pred_scores))
                pred_bbox = pred_bboxes[max_score_idx]
            else:
                # Fallback: assume Top-1 is the first one (or only one)
                pred_bbox = pred_bboxes[0]
                
            iou = calculate_iou(pred_bbox, gt_bbox)
        
        # Update counts
        for t in thresholds:
            if iou >= t:
                correct_counts[t] += 1
        
        total_evaluated += 1

    print("\n" + "="*40)
    print(f"Evaluation Results")
    print("="*40)
    print(f"Total Predictions: {len(pred_data)}")
    print(f"Matched Ground Truths: {total_evaluated}")
    if missing_gt_count > 0:
        print(f"Missing Ground Truths (Skipped): {missing_gt_count}")
        print("  (This might be due to path mismatch or data subset mismatch)")
    
    if total_evaluated == 0:
        print("No samples evaluated.")
        return

    for t in thresholds:
        accuracy = correct_counts[t] / total_evaluated
        print(f"Accuracy @ IoU {t:.1f}: {accuracy*100:.2f}% ({correct_counts[t]}/{total_evaluated})")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SAM3 Inference on DIOR-RSVG")
    parser.add_argument("--gt_json", type=str, default="/root/autodl-tmp/datasets/DIOR-RSVG/dior_rsvg_annotations_test.json", help="Ground Truth JSON file")
    parser.add_argument("--pred_json", type=str, default="dior_rsvg_results.json", help="Prediction JSON file")
    
    args = parser.parse_args()
    evaluate(args)
