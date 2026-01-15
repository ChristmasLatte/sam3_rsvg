
import os
import json
import torch
import numpy as np
import argparse
from PIL import Image
from tqdm import tqdm
from sam3 import build_sam3_image_model
from sam3.train.data.sam3_image_dataset import InferenceMetadata, FindQueryLoaded, Image as SAMImage, Datapoint
from sam3.train.data.collator import collate_fn_api as collate
from sam3.model.utils.misc import copy_data_to_device
from sam3.train.transforms.basic_for_api import ComposeAPI, RandomResizeAPI, ToTensorAPI, NormalizeAPI
from sam3.eval.postprocessors import PostProcessImage
from torch.serialization import safe_globals

# --------------------------
# Arguments Parsing
# --------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="SAM3 Inference on DIOR-RSVG Dataset")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for inference")
    parser.add_argument("--output_json", type=str, default="dior_rsvg_results.json", help="Output JSON file path")
    parser.add_argument("--input_json", type=str, default="/root/autodl-tmp/datasets/DIOR-RSVG/dior_rsvg_annotations_test.json", help="Input annotation JSON file")
    parser.add_argument("--test_limit", type=int, default=0, help="Limit number of samples for testing (0 for all)")
    return parser.parse_args()

# --------------------------
# Configuration & Setup
# --------------------------
args = parse_args()

sam3_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
checkpoint_dir = "/root/autodl-tmp/pre-trained-models/sam3"
checkpoint_path = f"{checkpoint_dir}/sam3.pt"
bpe_path = "/root/autodl-tmp/code/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# Helper Functions
# --------------------------
GLOBAL_COUNTER = 1

def create_empty_datapoint():
    return Datapoint(find_queries=[], images=[])

def set_image(datapoint, pil_image):
    w, h = pil_image.size
    datapoint.images = [SAMImage(data=pil_image, objects=[], size=[h, w])]

def add_text_prompt(datapoint, text_query):
    global GLOBAL_COUNTER
    assert len(datapoint.images) == 1, "please set the image first"
    w, h = datapoint.images[0].size
    datapoint.find_queries.append(
        FindQueryLoaded(
            query_text=text_query,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=GLOBAL_COUNTER,
                original_image_id=GLOBAL_COUNTER,
                original_category_id=1,
                original_size=[w, h],
                object_id=0,
                frame_index=0,
            )
        )
    )
    GLOBAL_COUNTER += 1
    return GLOBAL_COUNTER - 1

# --------------------------
# Main Execution
# --------------------------
def main():
    print(f"Loading annotations from {args.input_json}...")
    with open(args.input_json, 'r') as f:
        annotations = json.load(f)

    # Flatten the annotations to work with individual prompts
    # The structure seems to be List[Dict], where each Dict has "image" and "objects" list.
    # We need to iterate over objects to get each prompt.
    
    flat_samples = []
    for item in annotations:
        image_path = item["image"]
        for obj in item["objects"]:
            flat_samples.append({
                "image_path": image_path,
                "prompt": obj["description"],
                # You might want to keep other info like ground truth if needed for evaluation later
                # "ground_truth": obj["bbox_xyxy"] 
            })

    if args.test_limit > 0:
        flat_samples = flat_samples[:args.test_limit]
        print(f"Limiting to first {args.test_limit} samples.")
    
    print(f"Total samples to process: {len(flat_samples)}")

    # Load Model
    print("Loading model...")
    with safe_globals([np.core.multiarray._reconstruct]):
        model = build_sam3_image_model(
            bpe_path=bpe_path,
            device=device,
            eval_mode=True,
            checkpoint_path=checkpoint_path,
            load_from_HF=False,
        )

    # Transform & Postprocessor
    transform = ComposeAPI(
        transforms=[
            RandomResizeAPI(sizes=1008, max_size=1008, square=True, consistent_transform=False),
            ToTensorAPI(),
            NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )

    postprocessor = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        detection_threshold=0.0, # Set threshold to 0.0 to return all results
        to_cpu=True,
    )

    results_data = []

    # Batch Processing
    for i in tqdm(range(0, len(flat_samples), args.batch_size)):
        batch_samples = flat_samples[i : i + args.batch_size]
        
        datapoints = []
        query_ids = []
        valid_samples_indices = [] # Track which samples in batch were valid (image found)

        for idx, sample in enumerate(batch_samples):
            image_path = sample['image_path']
            prompt = sample['prompt']
            
            try:
                # Handle potentially different path formats if needed. 
                # Assuming absolute paths in json are correct or relative to root.
                # The provided json sample shows absolute paths: "/root/autodl-tmp/datasets/DIOR-RSVG/JPEGImages/00001.jpg"
                if not os.path.exists(image_path):
                     # Try prepending root if relative, though example shows absolute
                     # fallback logic could be added here
                     print(f"Warning: Image not found: {image_path}")
                     continue

                img = Image.open(image_path).convert("RGB")
            except Exception as e:
                print(f"Error loading {image_path}: {e}")
                continue
            
            dp = create_empty_datapoint()
            set_image(dp, img)
            qid = add_text_prompt(dp, prompt)
            
            datapoints.append(dp)
            query_ids.append(qid)
            valid_samples_indices.append(idx)

        if not datapoints:
            continue

        # Transform
        transformed_datapoints = [transform(dp) for dp in datapoints]

        # Collate & Inference
        batch = collate(transformed_datapoints, dict_key="dummy")["dummy"]
        batch = copy_data_to_device(batch, torch.device(device), non_blocking=True)

        with torch.autocast(device, dtype=torch.bfloat16):
            with torch.inference_mode():
                output = model(batch)
        
        # Debug print
        # print(f"Output keys: {output.keys()}")
        # if 'pred_logits' in output:
        #    print(f"Pred logits shape: {output['pred_logits'].shape}")
        #    print(f"Max logit: {output['pred_logits'].max()}")

        # Post-process
        processed_results = postprocessor.process_results(output, batch.find_metadatas)

        # Collect Results
        for j, qid in enumerate(query_ids):
            original_sample_idx = valid_samples_indices[j]
            sample = batch_samples[original_sample_idx]
            res = processed_results[qid]
            
            # Extract boxes and scores
            boxes = res['boxes'].tolist() if 'boxes' in res else []
            scores = res['scores'].tolist() if 'scores' in res else []
            
            # Keep only top-1 box if multiple found (assuming scores are sorted or we sort them)
            # PostProcessImage usually sorts by score descending if we rely on its internal logic, 
            # but let's ensure we take the max score one just in case.
            if len(scores) > 0:
                # Find index of max score
                max_score_idx = scores.index(max(scores))
                # Explicitly assign new single-item lists to avoid reference issues (though Python lists are mutable, reassignment is safe here)
                final_boxes = [boxes[max_score_idx]]
                final_scores = [scores[max_score_idx]]
                
                # Mask saving logic (Commented out as requested)
                # if 'masks' in res:
                #    mask = res['masks'][max_score_idx] # mask is likely [1, H, W] or [H, W] boolean/float tensor
                #    if isinstance(mask, torch.Tensor):
                #        mask = mask.cpu().numpy()
                #    
                #    # Ensure mask is binary (0 or 255) uint8
                #    mask_uint8 = (mask > 0.5).astype(np.uint8) * 255
                #    if mask_uint8.ndim == 3:
                #        mask_uint8 = mask_uint8.squeeze() # Remove channel dim if present
                #
                #    # Construct save path
                #    mask_filename = os.path.basename(sample['image_path']).replace('.jpg', f'_mask_{qid}.png')
                #    mask_save_path = os.path.join("masks_output", mask_filename)
                #    os.makedirs("masks_output", exist_ok=True)
                #    
                #    Image.fromarray(mask_uint8).save(mask_save_path)
            else:
                final_boxes = []
                final_scores = []

            result_entry = {
                "image_path": sample['image_path'],
                "text_prompt": sample['prompt'],
                "predicted_boxes": final_boxes,
                "scores": final_scores
            }
            results_data.append(result_entry)

    # Save to JSON
    print(f"Saving results to {args.output_json}...")
    with open(args.output_json, 'w') as f:
        json.dump(results_data, f, indent=4)
    print("Done.")

if __name__ == "__main__":
    main()
