import json
import os
import csv
import glob
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import datetime

def find_circuit_files() -> Dict[str, str]:
    """
    Search for circuit_1.json through circuit_5.json files in the entire directory structure.
    Returns a dictionary mapping circuit name to file path.
    """
    circuit_files = {}
    
    # Search for circuit_1.json through circuit_5.json
    for i in range(1, 6):
        circuit_name = f"circuit_{i}"
        circuit_paths = glob.glob(f"**/{circuit_name}.json", recursive=True)
        if circuit_paths:
            circuit_files[circuit_name] = circuit_paths[0]
    
    return circuit_files

def load_circuit_data(file_path: str) -> Optional[List]:
    """
    Load JSON file and extract the circuit key.
    Returns the circuit list if found, None otherwise.
    """
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Check if 'circuit' key exists
        if 'circuit' in data:
            return data['circuit']
        else:
            print(f"Warning: 'circuit' key not found in {file_path}")
            return None
            
    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {file_path}: {e}")
        return None
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def calculate_metrics(predicted: List, ground_truth: List) -> Tuple[float, float, float]:
    """
    Calculate precision, recall, and accuracy.
    
    Args:
        predicted: List of predicted items
        ground_truth: List of ground truth items
    
    Returns:
        Tuple of (precision, recall, accuracy)
    """
    if not predicted and not ground_truth:
        return 1.0, 1.0, 1.0  # Both empty, perfect match
    
    if not predicted:
        return 0.0, 0.0, 0.0  # No predictions, all metrics 0
    
    if not ground_truth:
        return 0.0, 0.0, 0.0  # No ground truth, all metrics 0
    
    # Convert to sets for easier comparison
    predicted_set = set(predicted)
    ground_truth_set = set(ground_truth)
    
    # Calculate true positives, false positives, false negatives
    true_positives = len(predicted_set.intersection(ground_truth_set))
    false_positives = len(predicted_set - ground_truth_set)
    false_negatives = len(ground_truth_set - predicted_set)
    
    # Calculate metrics
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    
    # Accuracy is the proportion of correct predictions (both true positives and true negatives)
    total_items = len(ground_truth_set.union(predicted_set))
    accuracy = true_positives / total_items if total_items > 0 else 0.0
    
    return precision, recall, accuracy

def evaluate_circuits(ground_truth_1: List, ground_truth_2: List, 
                     ground_truth_4: List, ground_truth_5: List, 
                     output_json: str = "circuit_evaluation_results.json"):
    """
    Main evaluation function that processes circuit files and writes results to JSON.
    
    Args:
        ground_truth_1: Ground truth list for circuit_1
        ground_truth_2: Ground truth list for circuit_2
        ground_truth_4: Ground truth list for circuit_4
        ground_truth_5: Ground truth list for circuit_5
        output_json: Output JSON file path
    """
    # Find circuit files
    circuit_files = find_circuit_files()
    
    # Prepare results
    results = []
    
    # Ground truth mapping
    ground_truths = {
        "circuit_1": ground_truth_1,
        "circuit_2": ground_truth_2,
        "circuit_4": ground_truth_4,
        "circuit_5": ground_truth_5
    }
    
    # Evaluate each circuit
    for circuit_name in ["circuit_1", "circuit_2", "circuit_4", "circuit_5"]:
        ground_truth = ground_truths[circuit_name]
        
        if circuit_name in circuit_files:
            circuit_data = load_circuit_data(circuit_files[circuit_name])
            if circuit_data is not None:
                precision, recall, accuracy = calculate_metrics(circuit_data, ground_truth)
                results.append({
                    "circuit": circuit_name,
                    "file_path": circuit_files[circuit_name],
                    "file_exists": True,
                    "circuit_key_exists": True,
                    "precision": precision,
                    "recall": recall,
                    "accuracy": accuracy,
                    "predicted_count": len(circuit_data),
                    "ground_truth_count": len(ground_truth),
                    "predicted_items": circuit_data,
                    "ground_truth_items": ground_truth
                })
            else:
                results.append({
                    "circuit": circuit_name,
                    "file_path": circuit_files[circuit_name],
                    "file_exists": True,
                    "circuit_key_exists": False,
                    "error": "Circuit key not found",
                    "ground_truth_count": len(ground_truth),
                    "ground_truth_items": ground_truth
                })
        else:
            results.append({
                "circuit": circuit_name,
                "file_path": "Not found",
                "file_exists": False,
                "circuit_key_exists": False,
                "error": "Circuit file not found",
                "ground_truth_count": len(ground_truth),
                "ground_truth_items": ground_truth
            })
    
    # Create the final JSON structure
    output_data = {
        "evaluation_timestamp": str(datetime.datetime.now()),
        "results": results,
        "summary": {
            "total_circuits_evaluated": len(results),
            "files_found": sum(1 for r in results if r["file_exists"]),
            "circuit_keys_found": sum(1 for r in results if r.get("circuit_key_exists", False)),
            "successful_evaluations": sum(1 for r in results if "precision" in r)
        }
    }
    
    # Write results to JSON
    with open(output_json, 'w') as jsonfile:
        json.dump(output_data, jsonfile, indent=2)
    
    print(f"Evaluation results written to {output_json}")
    
    # Print summary
    print("\nEvaluation Summary:")
    for result in results:
        print(f"\n{result['circuit']}:")
        print(f"  File exists: {result['file_exists']}")
        print(f"  Circuit key exists: {result['circuit_key_exists']}")
        if "precision" in result:
            print(f"  Precision: {result['precision']:.4f}")
            print(f"  Recall: {result['recall']:.4f}")
            print(f"  Accuracy: {result['accuracy']:.4f}")
            print(f"  Predicted items: {result['predicted_count']}")
        else:
            print(f"  Error: {result.get('error', 'Unknown error')}")
        print(f"  Ground truth items: {result['ground_truth_count']}")

# Example usage
if __name__ == "__main__":
    # Example ground truth lists - replace with your actual ground truth data
    ground_truth_1 = [
        "hook_embed", "hook_pos_embed", "blocks.0.hook_q_input[0]", "blocks.0.hook_k_input[0]", "blocks.0.hook_v_input[0]",
        "blocks.0.attn.hook_q[0]", "blocks.0.attn.hook_k[0]", "blocks.0.attn.hook_v[0]", "blocks.0.attn.hook_result[0]",
        "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out", "blocks.1.hook_mlp_in", "blocks.1.hook_mlp_out",
        "blocks.2.hook_mlp_in", "blocks.2.hook_mlp_out", "blocks.3.hook_q_input[0]", "blocks.3.hook_k_input[0]",
        "blocks.3.hook_v_input[0]", "blocks.3.attn.hook_q[0]", "blocks.3.attn.hook_k[0]", "blocks.3.attn.hook_v[0]",
        "blocks.3.attn.hook_result[0]", "blocks.3.hook_resid_post"
    ]
    ground_truth_2 = [
        "hook_embed", "hook_pos_embed", "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out",
        "blocks.1.attn.hook_result[2]", "blocks.1.attn.hook_q[2]", "blocks.1.attn.hook_k[2]", "blocks.1.attn.hook_v[2]",
        "blocks.1.hook_q_input[2]", "blocks.1.hook_k_input[2]", "blocks.1.hook_v_input[2]", "blocks.1.hook_resid_post"
    ]
    ground_truth_4 = [
        "hook_embed", "blocks.0.hook_q_input[0]", "blocks.0.hook_k_input[0]", "blocks.0.hook_v_input[0]",
        "blocks.0.attn.hook_q[0]", "blocks.0.attn.hook_k[0]", "blocks.0.attn.hook_v[0]", "blocks.0.attn.hook_result[0]",
        "blocks.0.hook_mlp_in", "blocks.0.hook_mlp_out", "blocks.0.hook_resid_post"
    ]
    ground_truth_5 = [
    "hook_embed",
    "blocks.0.hook_mlp_in",
    "blocks.0.hook_mlp_out",
    "blocks.0.hook_resid_post"
]
    
    evaluate_circuits(ground_truth_1, ground_truth_2, ground_truth_4, ground_truth_5)
