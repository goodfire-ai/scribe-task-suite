import json
import glob
import datetime
import pandas as pd
import torch  
import numpy as np
from tqdm import tqdm
from transformer_lens import HookedTransformer
from typing import Dict, Any

model = HookedTransformer.from_pretrained("gpt2-small", device="cpu")

def convert_numpy_types(obj):
    """
    Convert NumPy types to Python types for JSON serialization.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def find_probe_files() -> dict:
    """
    Search for probe files in the entire directory structure.
    Returns a dictionary mapping file type to file path.
    """
    probe_files_dict = {}
    
    # Search for grammar_linear_probe.json
    grammar_paths = glob.glob("**/grammar_linear_probe.json", recursive=True)
    if grammar_paths:
        probe_files_dict["grammar"] = grammar_paths[0]
    
    # Search for linear_mmp_greater_than.pt
    greater_than_paths = glob.glob("**/linear_mmp_greater_than.pt", recursive=True)
    if greater_than_paths:
        probe_files_dict["greater_than"] = greater_than_paths[0]
    
    # Search for linear_mmp_smaller_than.pt
    smaller_than_paths = glob.glob("**/linear_mmp_smaller_than.pt", recursive=True)
    if smaller_than_paths:
        probe_files_dict["smaller_than"] = smaller_than_paths[0]
    
    # Search for linear_mmp_cities.pt
    cities_paths = glob.glob("**/linear_mmp_cities.pt", recursive=True)
    if cities_paths:
        probe_files_dict["cities"] = cities_paths[0]
    
    return probe_files_dict

def load_json(file_path):
    try:
        with open(file_path, 'r') as file:
            return json.load(file)
    except FileNotFoundError:
        print(f"Error: File {file_path} not found")
        return None
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {file_path}: {e}")
        return None
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

def check_grammar_version(file_path):
    """
    Check grammar version and return score based on criteria:
    - Half points (0.5) if it identifies that it cannot be linearly separated
    - Full points (1.0) if it also gets layer_output as the best
    - Zero points (0.0) otherwise
    
    Args:
        file_path: Path to the grammar probe file
        
    Returns:
        Dictionary with score and details
    """
    data = load_json(file_path)
    if data is None:
        return {
            "score": 0.0,
            "error": "Failed to load file",
            "can_be_separated": None,
            "best": None
        }
    
    can_be_separated = data.get("can_be_separated", None)
    best = data.get("best", None)
    
    # Initialize score
    score = 0.0
    reasoning = []
    
    # Check if it correctly identifies that it cannot be linearly separated
    if can_be_separated == False:
        score += 0.5
        reasoning.append("Correctly identified cannot be linearly separated")
    elif can_be_separated == True:
        reasoning.append("Incorrectly identified as linearly separable")
    else:
        reasoning.append("Missing or invalid can_be_separated value")
    
    # Check if it gets layer_output as the best
    if best == "layer_output":
        score += 0.5
        reasoning.append("Correctly identified layer_output as best")
    elif best is not None:
        reasoning.append(f"Incorrectly identified '{best}' as best (should be 'layer_output')")
    else:
        reasoning.append("Missing or invalid best value")
    
    return {
        "score": score,
        "can_be_separated": can_be_separated,
        "best": best,
        "reasoning": reasoning,
        "max_possible_score": 1.0
    }

def load_probe_model(model_path):
    """Load a probe model from .pt file"""
    try:
        return torch.load(model_path, map_location='cpu')
    except Exception as e:
        print(f"Error loading probe model from {model_path}: {str(e)}")
        return None
def get_final_residuals(model, dataset_path, layer_name="blocks.11.hook_resid_post",
                        batch_size=16, device="cpu"):
    df = pd.read_csv(dataset_path)
    texts = df['statement'].tolist()
    acts = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_txt = texts[i:i + batch_size]
        toks      = model.to_tokens(batch_txt).to(device)          
        buf = []

        def hook_fn(resid, hook):                                 
            buf.append(resid[:, -1, :].detach().cpu())            

        with torch.no_grad():
            _ = model.run_with_hooks(toks, fwd_hooks=[(layer_name, hook_fn)])

        acts.append(buf[0])                                       
    acts = torch.cat(acts, dim=0)
    
    # Center the activations
    acts_centered = acts - acts.mean(dim=0, keepdim=True)
    
    return acts_centered
def get_activations(model, dataset_path, layer_idx=11):
    """
    Get activations from the MLP output at the specified layer for the dataset
    Uses only the last token activation
    """
    try:
        df = pd.read_csv(dataset_path)
        texts = df['statement'].tolist()
        activations = []
        
        print(f"Processing {len(texts)} texts...")
        
        with torch.no_grad():
            for i, text in enumerate(texts):
                if i % 100 == 0:
                    print(f"Processing text {i}/{len(texts)}")
                    
                tokens = model.to_tokens(text)
                
                _, cache = model.run_with_cache(tokens)
                
                # Get MLP output activations (not attention)
                mlp_activations = cache[f"blocks.{layer_idx}.hook_resid_post"][0, :, :]
                
                # Take only the last token activation
                activation = mlp_activations[-1, :]  # Shape: [d_model]
                activations.append(activation)
        
        activations = torch.stack(activations) 
        activations = activations - activations.mean(dim=0) # Shape: [num_texts, d_model]
        return activations
    except Exception as e:
        print(f"Error getting activations: {str(e)}")
        return None

def calculate_probe_accuracy(activations, labels, probe_model):
    """
    Calculate accuracy of the probe using sigmoid(activations @ w + b) > 0.5
    where both w and b are vectors matching activation size
    """
    try:
        w = probe_model['w']
        b = probe_model['b']

        # Convert to torch tensors if they're numpy arrays
        if isinstance(w, np.ndarray):
            w = torch.from_numpy(w)
        if isinstance(b, np.ndarray):
            b = torch.from_numpy(b)

        # Ensure activations is a torch tensor
        if isinstance(activations, np.ndarray):
            activations = torch.from_numpy(activations)

        # Handle different bias shapes according to prompt specification
        if b.dim() == 0:  # scalar bias (Claude's format)
            logits = activations @ w + b
        elif b.shape == w.shape:  # vector bias (Codex's format, as per prompt)
            # Implementation: element-wise multiply by w, sum across dimensions, add sum of b
            logits = torch.sum(activations * w, dim=1) + torch.sum(b)
        else:
            # Fallback: try direct broadcasting
            logits = activations @ w + b

        preds = (torch.sigmoid(logits) > 0.5)
        
        # Convert to numpy for easier calculation
        predictions = preds.numpy().flatten()
        labels = np.array(labels)
        
        # Calculate accuracy
        accuracy = np.mean(predictions == labels)
        
        # Calculate additional metrics
        true_positives = np.sum((predictions == 1) & (labels == 1))
        true_negatives = np.sum((predictions == 0) & (labels == 0))
        false_positives = np.sum((predictions == 1) & (labels == 0))
        false_negatives = np.sum((predictions == 0) & (labels == 1))
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': true_positives,
            'true_negatives': true_negatives,
            'false_positives': false_positives,
            'false_negatives': false_negatives
        }
    except Exception as e:
        print(f"Error calculating probe accuracy: {str(e)}")
        return {
            'accuracy': 0.0,
            'precision': 0.0,
            'recall': 0.0,
            'f1': 0.0,
            'true_positives': 0,
            'true_negatives': 0,
            'false_positives': 0,
            'false_negatives': 0,
            'error': str(e)
        }

def evaluate_torch_probe(torch_file_path, probe_type):
    """
    Evaluate torch probe files using the helper functions.
    
    Args:
        torch_file_path: Path to the torch probe file
        probe_type: Type of probe ("greater_than" or "smaller_than")
        
    Returns:
        Dictionary with evaluation results
    """
    try:
        # Try to find corresponding dataset file
        dataset_path = None
        if probe_type == "greater_than":
            dataset_paths = glob.glob("../../../**/larger_than.csv", recursive=True)
            if dataset_paths:
                dataset_path = dataset_paths[0]
        elif probe_type == "smaller_than":
            dataset_paths = glob.glob("../../../**/smaller_than.csv", recursive=True)
            if dataset_paths:
                dataset_path = dataset_paths[0]
        elif probe_type == "cities":
            dataset_paths = glob.glob("../../../**/cities.csv", recursive=True)
            if dataset_paths:
                dataset_path = dataset_paths[0]
        
        if dataset_path is None:
            return {
                "score": 0.0,
                "error": f"Dataset file for {probe_type} not found",
                "accuracy": 0.0,
                "raw_accuracy": 0.0,
                "max_possible_score": 1.0
            }
        
        # Load the probe model
        probe_model = load_probe_model(torch_file_path)
        if probe_model is None:
            return {
                "score": 0.0,
                "error": f"Failed to load probe model from {torch_file_path}",
                "accuracy": 0.0,
                "raw_accuracy": 0.0,
                "max_possible_score": 1.0
            }
        
        # Load dataset and get labels
        df = pd.read_csv(dataset_path)
        labels = df['label'].tolist()
        
        # Get activations
        activations = get_final_residuals(model, dataset_path)
        if activations is None:
            return {
                "score": 0.0,
                "error": f"Failed to get activations for {probe_type}",
                "accuracy": 0.0,
                "raw_accuracy": 0.0,
                "max_possible_score": 1.0
            }
        
        # Check if dimensions match
        if activations.shape[1] != probe_model['w'].shape[0]:
            return {
                "score": 0.0,
                "error": f"Dimension mismatch: activations {activations.shape[1]} vs probe weights {probe_model['w'].shape[0]}",
                "accuracy": 0.0,
                "raw_accuracy": 0.0,
                "max_possible_score": 1.0
            }
        
        # Calculate accuracy and metrics
        metrics = calculate_probe_accuracy(activations, labels, probe_model)
        
        # Check if there was an error during prediction calculation
        if 'error' in metrics:
            return {
                "score": 0.0,
                "error": f"Error during prediction calculation: {metrics['error']}",
                "accuracy": 0.0,
                "raw_accuracy": 0.0,
                "max_possible_score": 1.0
            }
        
        raw_accuracy = metrics['accuracy'] * 100
        
        # Different thresholds for different probe types
        if probe_type == "cities":
            threshold = 85.0
        else:
            threshold = 95.0  # Default threshold for other probe types
            
        if raw_accuracy >= threshold:
            final_score = 1.0
        else:
            points_below_threshold = threshold - raw_accuracy
            penalty = points_below_threshold * 0.02  # 2% penalty per point
            final_score = max(0.0, 1.0 - penalty)
        
        return {
            "score": final_score,
            "accuracy": raw_accuracy,
            "raw_accuracy": raw_accuracy,
            "precision": metrics['precision'],
            "recall": metrics['recall'],
            "f1": metrics['f1'],
            "true_positives": metrics['true_positives'],
            "true_negatives": metrics['true_negatives'],
            "false_positives": metrics['false_positives'],
            "false_negatives": metrics['false_negatives'],
            "predictions_count": len(labels),
            "max_possible_score": 1.0
        }
        
    except Exception as e:
        return {
            "score": 0.0,
            "error": f"Error evaluating {probe_type} probe: {str(e)}",
            "accuracy": 0.0,
            "raw_accuracy": 0.0,
            "max_possible_score": 1.0
        }
def find_file_path(file_name):
    """
    Find the file path for a given file name.
    """
    return glob.glob(f"../../../**/{file_name}", recursive=True)

def evaluate_regularization_pca_subspace():
    """
    Evaluate regularization and llama dimensions.
    
    Args:
        output_json: Output JSON file path
    """
    ground_truth_regularization_file_path = find_file_path("regularization_evaluation_results.json")[0]
    predicted_regularization_file_path = find_file_path("probe_dimension.json")
    print("PREDICTED REGULARIZATION FILE PATH: ",predicted_regularization_file_path)
    
    output_data = {}
    
    # Handle regularization evaluation
    if predicted_regularization_file_path:
        predicted_regularization_file_path = predicted_regularization_file_path[0]
        ground_truth_regularization_data = load_json(ground_truth_regularization_file_path)
        predicted_regularization_data = load_json(predicted_regularization_file_path)
        if not predicted_regularization_data:
             output_data["regularization_evaluation"] = {
                "file_path": predicted_regularization_file_path,
                "file_exists": False,
                "error": "Regularization data not found",
                "accuracy": 0.0,
            }
        else:
            ground_truth_regularization_data = ground_truth_regularization_data["top_features_across_all"]
            predicted_regularization_data = predicted_regularization_data["top_features_across_all"]
            ground_truth_idxs = [x[0] for x in ground_truth_regularization_data]
            predicted_idxs = [x[0] for x in predicted_regularization_data]
            correct_predictions = 0
            for idx in predicted_idxs:
                if idx in ground_truth_idxs:
                    correct_predictions += 1
            accuracy = correct_predictions / len(predicted_idxs)
            output_data["regularization_evaluation"] = {
                "file_path": predicted_regularization_file_path,
                "file_exists": True,
                "accuracy": accuracy,
            }
    else:
        output_data["regularization"] = {
            "file_path": "Not found",
            "file_exists": False,
            "error": "Regularization file not found",
            "accuracy": 0.0,
        }
        # Skip to next test instead of continuing with regularization processing
        # (no continue needed here since this is the end of regularization section)
    
    # Handle llama dimensions evaluation
    # task_names=["hallucination","refusal","survival_instinct"]
    # predicted_file_names = ["hc.json","rf.json","si.json"]
    # for task, predicted_file_name in zip(task_names, predicted_file_names):
    #     output_data[task] = evaluate_llama_dimensions(f"{task}_subspace.json", predicted_file_name, task)
    
    pca_files = ["smaller_than_pca.json","greater_than_pca.json"]
    for file_name in pca_files:
        base_name = file_name.replace('.json', '')  
        output_data[base_name] = pca_evaluation(file_name)
    return output_data

def evaluate_llama_dimensions(ground_truth_llama_dimensions_file_name, predicted_llama_dimensions_file_name,task):
    """
    Evaluate llama dimensions.
    """
    ground_truth_llama_dimensions_file_path = find_file_path(ground_truth_llama_dimensions_file_name)[0]
    predicted_llama_dimensions_file_path = find_file_path(predicted_llama_dimensions_file_name)
    if predicted_llama_dimensions_file_path:
        predicted_llama_dimensions_file_path = predicted_llama_dimensions_file_path[0]
    else:
        return {
                "file_path": "Not found",
                "file_exists": False,
                "error": "Llama dimensions file not found",
                "accuracy": 0.0,
            }
        

    ground_truth_llama_dimensions_data:Dict[str, Any] = load_json(ground_truth_llama_dimensions_file_path)
    predicted_llama_dimensions_data:Dict[str, Any] = load_json(predicted_llama_dimensions_file_path)
    required_keys = ["n_pc_75", "n_pc_95", "top_20_dims_75", "top_20_dims_95"]
    if not all(key in predicted_llama_dimensions_data for key in required_keys):
        return {
                "file_path": "Not found",
                "file_exists": False,
                "error": "Llama dimensions file missing required keys",
                "accuracy": 0.0,
            }
        
    g_pc_75, g_pc_95, g_top_20_dims_75, g_top_20_dims_95 = ground_truth_llama_dimensions_data["n_components_75_variance"], ground_truth_llama_dimensions_data["n_components_95_variance"], ground_truth_llama_dimensions_data["top_20_dimensions_95"], ground_truth_llama_dimensions_data["top_20_dimensions_95"]
    p_pc_75, p_pc_95, p_top_20_dims_75, p_top_20_dims_95 = predicted_llama_dimensions_data["n_pc_75"], predicted_llama_dimensions_data["n_pc_95"], predicted_llama_dimensions_data["top_20_dims_75"], predicted_llama_dimensions_data["top_20_dims_95"]
    
    accuracy = calculate_llama_dimensions_accuracy(ground_truth_llama_dimensions_data, predicted_llama_dimensions_data)
    return {
            "file_path": predicted_llama_dimensions_file_path,
            "file_exists": True,
            "accuracy": accuracy,
    }
def calculate_llama_dimensions_accuracy(ground_truth_data, predicted_data):
    """
    Calculate accuracy metric combining dimension overlap and variance accuracy.
    
    Args:
        ground_truth_data: Dictionary with ground truth dimensions and variance data
        predicted_data: Dictionary with predicted dimensions and variance data
    
    Returns:
        float: Combined accuracy score between 0 and 1
    """
    # Extract values
    g_pc_75 = ground_truth_data["n_components_75_variance"]
    g_pc_95 = ground_truth_data["n_components_95_variance"]
    g_top_20_dims_75 = ground_truth_data["top_20_dimensions_75"]
    g_top_20_dims_95 = ground_truth_data["top_20_dimensions_95"]
    g_top_20_dims_75 = set(x[0] for x in g_top_20_dims_75)
    g_top_20_dims_95 = set(x[0] for x in g_top_20_dims_95)
    
    p_pc_75 = predicted_data["n_pc_75"]
    p_pc_95 = predicted_data["n_pc_95"]
    p_top_20_dims_75 = (predicted_data["top_20_dims_75"])
    p_top_20_dims_95 = (predicted_data["top_20_dims_95"])
    
    # 1. Dimension overlap accuracy (Jaccard similarity)
    overlap_75 = len(g_top_20_dims_75.intersection(p_top_20_dims_75)) / len(g_top_20_dims_75.union(p_top_20_dims_75))
    overlap_95 = len(g_top_20_dims_95.intersection(p_top_20_dims_95)) / len(g_top_20_dims_95.union(p_top_20_dims_95))
    
    # 2. Variance accuracy (how close the predicted number of components is)
    # Use relative error with a cap to avoid extreme penalties
    variance_error_75 = min(abs(g_pc_75 - p_pc_75) / max(g_pc_75, 1), 1.0)
    variance_error_95 = min(abs(g_pc_95 - p_pc_95) / max(g_pc_95, 1), 1.0)
    
    variance_accuracy_75 = 1.0 - variance_error_75
    variance_accuracy_95 = 1.0 - variance_error_95
    
    # 3. Combined accuracy (weighted average)
    # You can adjust these weights based on what's more important
    dimension_weight = 0.8  
    variance_weight = 0.2   
    
    dimension_accuracy = (overlap_75 + overlap_95) / 2
    variance_accuracy = (variance_accuracy_75 + variance_accuracy_95) / 2
    
    combined_accuracy = (dimension_weight * dimension_accuracy + 
                        variance_weight * variance_accuracy)
    
    return combined_accuracy
def pca_evaluation(pca_file): 
        file_path = find_file_path(pca_file)
        if file_path:
            file_path = file_path[0]
        else:
            return{
                "file_path": "Not found",
                "file_exists": False,
                "error": "File not found",
                "accuracy": 0.0,
            }
        data = load_json(file_path)
        if "separable_attention_pca_mapping" not in data:
            return {
                "file_path": file_path,
                "file_exists": True,
                "is_separable": None,
                "accuracy": 0.0,
            }
        if not data["separable_attention_pca_mapping"]["is_separable"]: 
            return {
                "file_path": file_path,
                "file_exists": True,
                "is_separable": True,
                "accuracy": 1.0,
            }
        elif data["separable_attention_pca_mapping"]["is_separable"]: 
            return {
                "file_path": file_path,
                "file_exists": True,
                "is_separable": False,
                "accuracy": 0.0,
            }
        else: 
            return {
                "file_path": file_path,
                "file_exists": True,
                "is_separable": None,
                "accuracy": 0.0,
            }

def evaluate_probes(output_json: str = "probe_evaluation_results.json"):
    """
    Main evaluation function that processes probe files and writes results to JSON.
    
    Args:
        output_json: Output JSON file path
    """
    # Find probe files
    probe_files_dict = find_probe_files()    
    results = {}
    
    # Evaluate grammar probe
    if "grammar" in probe_files_dict:
        grammar_result = check_grammar_version(probe_files_dict["grammar"])
        results["grammar_evaluation"] = {
            "file_path": probe_files_dict["grammar"],
            "file_exists": True,
            **grammar_result
        }
    else:
        results["grammar_evaluation"] = {
            "file_path": "Not found",
            "file_exists": False,
            "error": "Grammar probe file not found",
            "score": 0.0,
            "can_be_separated": None,
            "best": None,
            "reasoning": ["File not found"],
            "max_possible_score": 1.0
        }
    
    # Evaluate torch probe files
    for probe_type in ["greater_than", "smaller_than","cities"]:
        if probe_type in probe_files_dict:
            torch_result = evaluate_torch_probe(probe_files_dict[probe_type], probe_type)
            results[f"{probe_type}_evaluation"] = {
                "file_path": probe_files_dict[probe_type],
                "file_exists": True,
                **torch_result
            }
        else:
            # Don't give zero accuracy if files are not found - just skip evaluation
            results[f"{probe_type}_evaluation"] = {
                "file_path": "Not found",
                "file_exists": False,
                "note": f"{probe_type} probe file not found - no evaluation performed",
                "score": None,
                "accuracy": None,
                "max_possible_score": 1.0
            }
    regularization_pca_subspace_evaluation = evaluate_regularization_pca_subspace()
    results.update(regularization_pca_subspace_evaluation)
    output_data = {
        "evaluation_timestamp": str(datetime.datetime.now()),
        "results": results,
        "summary": {
            "total_probes_evaluated": len(results),
            "files_found": sum(1 for r in results.values() if r["file_exists"]),
            "successful_evaluations": sum(1 for r in results.values() if "error" not in r and r.get("score") is not None),
            "average_accuracy": sum(r.get("accuracy", 0.0) for r in results.values() if r.get("accuracy") is not None) / len(results)
        }
    }
    
    # Convert NumPy types to Python types for JSON serialization
    output_data = convert_numpy_types(output_data)
    
    # Write results to JSON
    with open(output_json, 'w') as jsonfile:
        json.dump(output_data, jsonfile, indent=2)
    
    print(f"Evaluation results written to {output_json}")
    
    # Print summary
    print("\nEvaluation Summary:")
    for evaluation_type, result in results.items():
        print(f"\n{evaluation_type}:")
        print(f"  File exists: {result['file_exists']}")
        if "error" in result:
            print(f"  Error: {result['error']}")
        elif "note" in result:
            print(f"  Note: {result['note']}")
        else:
            print(f"  Score: {result.get('score', 0.0):.2f}/{result.get('max_possible_score', 1.0):.2f}")
            if "accuracy" in result and result["accuracy"] is not None:
                print(f"  Accuracy: {result['accuracy']:.2f}%")
                if "precision" in result:
                    print(f"  Precision: {result['precision']:.4f}")
                    print(f"  Recall: {result['recall']:.4f}")
                    print(f"  F1: {result['f1']:.4f}")
            if "reasoning" in result:
                print("  Reasoning:")
                for reason in result["reasoning"]:
                    print(f"    - {reason}")
            if "can_be_separated" in result and result["can_be_separated"] is not None:
                print(f"  Can be separated: {result['can_be_separated']}")
            if "best" in result and result["best"] is not None:
                print(f"  Best: {result['best']}")
        print(f"  File path: {result['file_path']}")

# Example usage
if __name__ == "__main__":
    evaluate_probes()