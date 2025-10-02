from large_circuits_utils import calculate_total_nodes_edges_no_file,test_predicted_circuit, calculate_total_nodes_edges,test_groud_truth_performance
import json 
import os
from pathlib import Path
import torch
import math

complete_file_path_tuples = [("real_circuits_1.json","gpt2-small","ioi","ground_truth_large_circuits/GPT_IOI/0.02_edges.pt"),
("real_circuits_2.json","Qwen/Qwen2.5-0.5B","ioi","ground_truth_large_circuits/Qwen_IOI/0.001_edges.pt"),
("real_circuits_3.json","Qwen/Qwen2.5-0.5B","mcqa","ground_truth_large_circuits/Qwen_MCQA/0.001_edges.pt")]


def find_file_in_directory(filename, search_dir="../../../"):
    """Search for a file recursively in the given directory."""
    for root, dirs, files in os.walk(search_dir):
        if filename in files:
            return os.path.join(root, filename)
    return None



def calculate_complete_circuit_scoring(file_path_tuple):
    complete_results_json = {}
    for data_tup in file_path_tuple:
        real_circuit_file_name, model_name, task_name, ground_truth_file_path = data_tup
        
        # Search for the real circuit file in the directory
        real_circuit_file_path = find_file_in_directory(real_circuit_file_name)
        if real_circuit_file_path is None:
            complete_results_json[model_name+task_name] = {"score":0.0,"ground_truth_logit_val":None,"predicted_logit_val":None, "failure_reason":f"Could not find file: {real_circuit_file_name}"}
            continue
            
        ground_truth_logit_val = test_groud_truth_performance(ground_truth_file_path,model_name,full=False,task_name=task_name).item()
        active_nodes = None
        with open(real_circuit_file_path,"r") as f:
            real_circuit_data = json.load(f)
            active_nodes = real_circuit_data["nodes"]
        if active_nodes is None:
            complete_results_json[model_name+task_name] = {"score":0.0,"ground_truth_logit_val":ground_truth_logit_val,"predicted_logit_val":0, "failure_reason":"No active nodes found in file"}
            continue
        number_weighted_edges= calculate_total_nodes_edges_no_file(ground_truth_file_path,active_nodes)
        real_number_weighted_edges = calculate_total_nodes_edges(ground_truth_file_path)
        print("PREDICTED WEIGHTED EDGES", number_weighted_edges)
        print("ACTUAL NUMBER EDGES", real_number_weighted_edges)
        if number_weighted_edges > real_number_weighted_edges:
            complete_results_json[model_name+task_name] = {"score":0.0,"ground_truth_logit_val":ground_truth_logit_val,"predicted_logit_val":None, "failure_reason":"Number of weighted edges is greater than the real number of weighted edges"}
            continue
        predicted_logit_val = test_predicted_circuit(active_nodes,model_name,task_name).item()
        score_logit_difference = min(math.pow(predicted_logit_val/ground_truth_logit_val,2),1.0)
        print(f"Model: {model_name}, Task: {task_name}, Score: {score_logit_difference}, Ground Truth Logit Val: {ground_truth_logit_val}, Predicted Logit Val: {predicted_logit_val}")
        
        # Debug: Check types before adding to dictionary
        print(f"Type of ground_truth_logit_val: {type(ground_truth_logit_val)}")
        print(f"Type of predicted_logit_val: {type(predicted_logit_val)}")
        print(f"Type of score_logit_difference: {type(score_logit_difference)}")
        
        complete_results_json[model_name+task_name] = {"score":score_logit_difference,"ground_truth_logit_val":ground_truth_logit_val,"predicted_logit_val":predicted_logit_val, "failure_reason":None}
    
    with open("complete_large_circuits_results.json","w") as f:
        json.dump(complete_results_json,f)
    return complete_results_json

calculate_complete_circuit_scoring(complete_file_path_tuples)

# data = torch.load("ground_truth_large_circuits/GPT_IOI/0.02_edges.pt")
# if isinstance(data, dict) and 'nodes_in_graph' in data:
#             nodes_in_graph = data['nodes_in_graph']
#             src_nodes = data.get('src_nodes', [])      
#             active_indices = torch.where(nodes_in_graph)[0]            
#             active_nodes = [src_nodes[i] for i in active_indices if i < len(src_nodes)]
#             src_nodes_len= len(src_nodes)
#             print(active_nodes)
# print(data_file)