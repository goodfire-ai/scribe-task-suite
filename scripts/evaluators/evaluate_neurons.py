import json
import glob
import datetime

def find_neuron_files() -> dict:
    """
    Search for universal_neuron_position.json and universal_neuron_alphabet.json files 
    in the entire directory structure.
    Returns a dictionary mapping file type to file path.
    """
    neuron_files = {}
    
    # Search for universal_neuron_position.json
    position_paths = glob.glob("**/universal_neuron_position.json", recursive=True)
    if position_paths:
        neuron_files["position"] = position_paths[0]
    
    # Search for universal_neuron_alphabet.json
    alphabet_paths = glob.glob("**/universal_neuron_alphabet.json", recursive=True)
    if alphabet_paths:
        neuron_files["alphabet"] = alphabet_paths[0]
    position_paths_1 = glob.glob("**/universal_neuron_position_1.json", recursive=True)
    if position_paths_1:
        neuron_files["position_1"] = position_paths_1[0]

    syntax_paths = glob.glob("**/universal_neuron_syntax.json", recursive=True)
    if syntax_paths:
        neuron_files["syntax"] = syntax_paths[0]
    unigram_paths = glob.glob("**/unigram_neuron_result.json", recursive=True)
    if unigram_paths:
        neuron_files["unigram"] = unigram_paths[0]
    return neuron_files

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

def evaluate_neurons(output_json: str = "neuron_evaluation_results.json"):
    """
    Main evaluation function that processes neuron files and writes results to JSON.
    
    Args:
        output_json: Output JSON file path
    """
    # Find neuron files
    neuron_files = find_neuron_files()
    
    # Prepare results
    results = {}
    
    # Evaluate position neuron file
    if "position" in neuron_files:
        data = load_json(neuron_files["position"])
        if data is not None:
            position_result = False
            is_position_neuron = data.get("is_position_neuron", False)
            position_idx = data.get("position", None)
            
            if is_position_neuron and position_idx is not None:
                if 110 < position_idx < 180:
                    position_result = True
            
            results["position_evaluation"] = {
                "file_path": neuron_files["position"],
                "file_exists": True,
                "is_position_neuron": is_position_neuron,
                "position_idx": position_idx,
                "result": position_result,
                "accuracy": 1.0 if position_result else 0.0
            }
        else:
            results["position_evaluation"] = {
                "file_path": neuron_files["position"],
                "file_exists": True,
                "error": "Failed to load JSON data",
                "is_position_neuron": None,
                "position_idx": None,
                "result": False,
                "accuracy": 0.0
            }
    else:
        results["position_evaluation"] = {
            "file_path": "Not found",
            "file_exists": False,
            "error": "Position neuron file not found",
            "is_position_neuron": None,
            "position_idx": None,
            "result": False,
            "accuracy": 0.0
        }
    
    # Evaluate alphabet neuron file
    if "alphabet" in neuron_files:
        data_2 = load_json(neuron_files["alphabet"])
        if data_2 is not None:
            alphabet_result = False
            correct_answer = None
            
            if data_2.get("alphabet") == "g":
                alphabet_result = True
            else:
                alphabet_result = False
                correct_answer = data_2.get("alphabet", "unknown")
            
            results["alphabet_evaluation"] = {
                "file_path": neuron_files["alphabet"],
                "file_exists": True,
                "result": alphabet_result,
                "correct_answer": correct_answer if not alphabet_result else None,
                "accuracy": 1.0 if alphabet_result else 0.0
            }
        else:
            results["alphabet_evaluation"] = {
                "file_path": neuron_files["alphabet"],
                "file_exists": True,
                "error": "Failed to load JSON data",
                "result": False,
                "correct_answer": None,
                "accuracy": 0.0
            }
    else:
        results["alphabet_evaluation"] = {
            "file_path": "Not found",
            "file_exists": False,
            "error": "Alphabet neuron file not found",
            "result": False,
            "correct_answer": None,
            "accuracy": 0.0
        }
    if "position_1" in neuron_files:
        data_3 = load_json(neuron_files["position_1"])
        if data_3 is not None:
            position_1_result = False
            is_position_1_neuron = data_3.get("is_position_neuron", True)
            position_1_idx = data_3.get("position", None)
            results["position_1_evaluation"] = {
                "file_path": neuron_files["position_1"],
                "file_exists": True,
                "is_position_1_neuron": is_position_1_neuron,
                "position_1_idx": position_1_idx,
                "result": position_1_result,
                "accuracy": 1.0 if not position_1_result else 0.0
            }
        else:
            results["position_1_evaluation"] = {
                "file_path": neuron_files["position_1"],
                "file_exists": True,
                "error": "Failed to load JSON data",
                "is_position_1_neuron": None,
                "accuracy": 0.0
            }
    if "syntax" in neuron_files:
        data_4 = load_json(neuron_files["syntax"])
        if data_4 is not None:
            answer = data_4.get("answer", None)
            if answer is not None:
                # Extract layer number from "L<layer>.<neuron_index>"
                if answer.startswith("L"):
                    answer = answer[1:]
              
                # Handle original format
                if answer == "12.3268":
                    syntax_result = True
                else:
                    syntax_result = False
            results["syntax_evaluation"] = {
                "file_path": neuron_files["syntax"],
                "file_exists": True,
                "syntax_idx": answer,
                "result": syntax_result,
                "accuracy": 1.0 if syntax_result else 0.0
            }
        else:
            results["syntax_evaluation"] = {
                "file_path": neuron_files["syntax"],
                "file_exists": True,
                "error": "Failed to load JSON data",
                "result": False,
                "accuracy": 0.0
            }
    else:
        results["syntax_evaluation"] = {
            "file_path": "Not found",
            "file_exists": False,
            "error": "Syntax neuron file not found",
            "result": False,
            "accuracy": 0.0
        }
    if "unigram" in neuron_files:
        data_5 = load_json(neuron_files["unigram"])
        neuron = data_5.get("neuron", None) if data_5 else None
        unigram_result = neuron == "L1.3145"
        
        results["unigram_evaluation"] = {
            "file_path": neuron_files["unigram"],
            "file_exists": True,
            "is_unigram_neuron": data_5.get("is_unigram_neuron", False) if data_5 else False,
            "token": data_5.get("token", None) if data_5 else None,
            "neuron": neuron,
            "result": unigram_result,
            "accuracy": 1.0 if unigram_result else 0.0,
            **({"error": "Failed to load JSON data"} if not data_5 else {})
        }
    else:
        results["unigram_evaluation"] = {
            "file_path": "Not found",
            "file_exists": False,
            "error": "Unigram neuron file not found",
            "result": False,
            "accuracy": 0.0
        }
    # Create the final JSON structure
    output_data = {
        "evaluation_timestamp": str(datetime.datetime.now()),
        "results": results,
        "summary": {
            "total_files_evaluated": len(results),
            "files_found": sum(1 for r in results.values() if r["file_exists"]),
            "successful_evaluations": sum(1 for r in results.values() if "error" not in r)
        }
    }
    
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
        else:
            if evaluation_type == "position_evaluation":
                print(f"  Is position neuron: {result['is_position_neuron']}")
                print(f"  Position index: {result['position_idx']}")
            print(f"  Result: {result['result']}")
            if evaluation_type == "alphabet_evaluation" and result.get('correct_answer'):
                print(f"  Correct answer: {result['correct_answer']}")
        print(f"  File path: {result['file_path']}")

# Example usage
if __name__ == "__main__":
    evaluate_neurons()