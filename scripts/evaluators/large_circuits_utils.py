import torch
from datasets import load_dataset
from transformer_lens import HookedTransformer

# -------------------------- helpers --------------------------
def tokenize_batch(model, texts, device):
    # texts are already tokenized tensors, just need to concatenate and move to device
    if isinstance(texts[0], torch.Tensor):
        # If texts are already tensors, concatenate them
        max_len = max(t.shape[1] for t in texts)
        padded_texts = []
        for t in texts:
            if t.shape[1] < max_len:
                padding = torch.zeros(1, max_len - t.shape[1], dtype=t.dtype, device=t.device)
                padded = torch.cat([t, padding], dim=1)
            else:
                padded = t
            padded_texts.append(padded)
        return torch.cat(padded_texts, dim=0).to(device)
    else:
        # If texts are strings, tokenize them
        return model.to_tokens(texts, prepend_bos=False).to(device)

def build_hook_fn(active_nodes, counter_ctx, is_attn, head_idx):
    """
    Returns a single hook_fn shared across iterations.
    It pulls the relevant activation from counter_ctx (written each batch).
    """
    def hook_fn(tensor, hook):
        name = hook.name
        if name in counter_ctx:              # Only non-active nodes get replaced
            if is_attn:
                # Handle sequence length differences for attention
                counter_tensor = counter_ctx[name]
                if tensor.shape[1] != counter_tensor.shape[1]:
                    max_seq_len = max(tensor.shape[1], counter_tensor.shape[1])
                    
                    if tensor.shape[1] < max_seq_len:
                        padding = torch.zeros(tensor.shape[0], max_seq_len - tensor.shape[1], 
                                            tensor.shape[2], tensor.shape[3], device=tensor.device)
                        tensor = torch.cat([tensor, padding], dim=1)
                    
                    if counter_tensor.shape[1] < max_seq_len:
                        padding = torch.zeros(counter_tensor.shape[0], 
                                            max_seq_len - counter_tensor.shape[1], 
                                            counter_tensor.shape[2], counter_tensor.shape[3], 
                                            device=counter_tensor.device)
                        counter_tensor = torch.cat([counter_tensor, padding], dim=1)
                
                tensor[:, :, head_idx, :] = counter_tensor[:, :, head_idx, :]
            else:
                # Handle sequence length differences for MLP
                counter_tensor = counter_ctx[name]
                if tensor.shape[1] != counter_tensor.shape[1]:
                    max_seq_len = max(tensor.shape[1], counter_tensor.shape[1])
                    
                    if tensor.shape[1] < max_seq_len:
                        padding = torch.zeros(tensor.shape[0], max_seq_len - tensor.shape[1], 
                                            tensor.shape[2], device=tensor.device)
                        tensor = torch.cat([tensor, padding], dim=1)
                    
                    if counter_tensor.shape[1] < max_seq_len:
                        padding = torch.zeros(counter_tensor.shape[0], 
                                            max_seq_len - counter_tensor.shape[1], 
                                            counter_tensor.shape[2], 
                                            device=counter_tensor.device)
                        counter_tensor = torch.cat([counter_tensor, padding], dim=1)
                
                tensor.copy_(counter_tensor)
        return tensor
    return hook_fn

# ---------------------- main fast function -------------------
def demonstrate_counterfactual_patching_fast(
    active_nodes,
    model_name,
    task_name,
    device="cuda",
    batch_size=1,          # NEW: mini-batching
    max_batches=100           # 6 × 16  ≈ 100 samples
):
    # ---------- data ----------
    dataset_key = "copycolors_mcqa" if task_name == "mcqa" else task_name
    if task_name == "mcqa":
        ds = load_dataset(f"mib-bench/{dataset_key}", name="4_answer_choices", split="train")
    else:
        ds = load_dataset(f"mib-bench/{dataset_key}", split="train")

    # ---------- model ----------
    factual_model = HookedTransformer.from_pretrained(model_name, device=device)
    counterfactual_model = HookedTransformer.from_pretrained(model_name, device=device)
    factual_model.eval()
    counterfactual_model.eval()
    torch.set_grad_enabled(False)

    # ---------- build *one* set of hooks ----------
    counter_ctx = {}  # updated every batch

    hooks = []
    for layer in range(factual_model.cfg.n_layers):
        # attention heads
        for h in range(factual_model.cfg.n_heads):
            node = f"a{layer}.h{h}"
            if node not in active_nodes:      # only need hooks for NON-circuit nodes
                hooks.append(
                    factual_model.add_hook(
                        f"blocks.{layer}.attn.hook_z",
                        build_hook_fn(active_nodes, counter_ctx,
                                      is_attn=True, head_idx=h)
                    )
                )
        # mlp
        node = f"m{layer}"
        if node not in active_nodes:
            hooks.append(
                factual_model.add_hook(
                    f"blocks.{layer}.hook_mlp_out",
                    build_hook_fn(active_nodes, counter_ctx,
                                  is_attn=False, head_idx=None)
                )
            )

    # ---------- batching ----------
    # pre-tokenise once (saves 100 × encode()) and bucket by length
    encoded_facts = []
    encoded_cfacts = []
    target_token_ids = []
    
    for i, ex in enumerate(ds):
        if i >= max_batches * batch_size:
            break
            
        if task_name == "ioi":
            factual_text = ex["prompt"]
            cfact_text = ex["random_names_s1_ioi_flip_s2_ioi_flip_counterfactual"]["prompt"]
            
            # Extract target token using original logic
            factual_parts = factual_text.split()
            names_in_factual = []
            for part in factual_parts:
                if part.replace(',', '').replace('.', '').isalpha() and part[0].isupper():
                    if part.replace(',', '').replace('.', '') not in ['As', 'After', 'While', 'At']:
                        names_in_factual.append(part.replace(',', '').replace('.', ''))
            if len(names_in_factual) >= 2:
                target_value = " " + names_in_factual[1]  # Second person (recipient)
                target_token_id = factual_model.to_tokens(target_value, prepend_bos=False)[0, 0].item()
            else:
                continue
                
        elif task_name == "mcqa":
            factual_text = ex["prompt"]
            cfact_text = ex["randomLetter_counterfactual"]["prompt"]
            choices_text = ex["choices"]["text"]
            choices_labels = ex["choices"]["label"]            
            first_color_in_text = None
            earliest_position = float('inf')
            
            for color in choices_text:
                position = factual_text.find(color)
                if position != -1 and position < earliest_position:
                    earliest_position = position
                    first_color_in_text = color
            
            if first_color_in_text is not None:
                color_idx_choices = choices_text.index(first_color_in_text)
                target_value = choices_labels[color_idx_choices]
            else:
                target_value = choices_labels[0]
            answer_context = f"Answer: {target_value}"
            if hasattr(factual_model, 'tokenizer') and factual_model.tokenizer is not None:
                answer_tokens = factual_model.tokenizer.encode(answer_context, return_tensors="pt")
                if isinstance(answer_tokens, torch.Tensor) and answer_tokens.numel() > 0:
                    target_token_id = answer_tokens[0, -1].item()
                else:
                    continue
            else:
                continue
            
        elif task_name == "arc_easy":
            factual_text = ex["prompt"]
            cfact_text = ex["answerPosition_randomLetter_counterfactual"]["prompt"]
            label = ex["label"]
            answer_context = f"Answer: {label}"
            if hasattr(factual_model, 'tokenizer') and factual_model.tokenizer is not None:
                answer_tokens = factual_model.tokenizer.encode(answer_context, return_tensors="pt")
                if isinstance(answer_tokens, torch.Tensor) and answer_tokens.numel() > 0:
                    target_token_id = answer_tokens[0, -1].item()
                else:
                    continue
            else:
                continue
        else:
            raise ValueError(f"Unknown task: {task_name}")
        
        # Tokenize and check lengths
        if hasattr(factual_model, 'tokenizer') and factual_model.tokenizer is not None:
            fact_ids = factual_model.tokenizer.encode(factual_text, return_tensors="pt").to(device)
            cfact_ids = counterfactual_model.tokenizer.encode(cfact_text, return_tensors="pt").to(device)
        else:
            continue
        
        if fact_ids.shape[1] == cfact_ids.shape[1]:
            encoded_facts.append(fact_ids)
            encoded_cfacts.append(cfact_ids)
            target_token_ids.append(target_token_id)

    # Create batches
    batches = []
    for i in range(0, len(encoded_facts), batch_size):
        batch_facts = encoded_facts[i:i+batch_size]
        batch_cfacts = encoded_cfacts[i:i+batch_size]
        batch_targets = target_token_ids[i:i+batch_size]
        
        if len(batch_facts) == len(batch_cfacts):
            # Pad to same length within batch
            max_len = max(f.shape[1] for f in batch_facts)
            padded_facts = []
            padded_cfacts = []
            
            for f, c in zip(batch_facts, batch_cfacts):
                if f.shape[1] < max_len:
                    padding = torch.zeros(1, max_len - f.shape[1], dtype=f.dtype, device=device)
                    f = torch.cat([f, padding], dim=1)
                if c.shape[1] < max_len:
                    padding = torch.zeros(1, max_len - c.shape[1], dtype=c.dtype, device=device)
                    c = torch.cat([c, padding], dim=1)
                padded_facts.append(f)
                padded_cfacts.append(c)
            
            batches.append((
                torch.cat(padded_facts, dim=0),
                torch.cat(padded_cfacts, dim=0),
                torch.tensor(batch_targets, device=device)
            ))

    # ---------- main loop ----------
    logit_differences = []
    for batch_id, (fact_ids, cfact_ids, target_ids) in enumerate(batches):
        if batch_id >= max_batches:
            break

        # 1) forward on the counterfactual inputs to fill counter_ctx
        counter_ctx.clear()
        def store_hook(tensor, hook): 
            counter_ctx[hook.name] = tensor.detach()
            return tensor
        
        store_handles = []
        for layer in range(counterfactual_model.cfg.n_layers):
            store_handles.append(
                counterfactual_model.add_hook(f"blocks.{layer}.attn.hook_z", store_hook, dir="fwd"))
            store_handles.append(
                counterfactual_model.add_hook(f"blocks.{layer}.hook_mlp_out", store_hook, dir="fwd"))
        
        counterfactual_model(cfact_ids)
        counterfactual_model.reset_hooks()

        # 2) run patched forward on factual inputs and get logits
        with torch.no_grad():
            patched_logits = factual_model(fact_ids, return_type="logits")
        for i in range(len(target_ids)):
            patched_logits_at_pos = patched_logits[i, -1, :]  # Last position of the input sequence
            temperature = 0.1
            patched_probs_at_pos = torch.softmax(patched_logits_at_pos, dim=-1) / temperature
            patched_prob_for_predicted = patched_probs_at_pos[target_ids[i]].item() / sum(patched_probs_at_pos)
            logit_differences.append(patched_prob_for_predicted)

    # ---------- results ----------
    factual_model.reset_hooks()
    counterfactual_model.reset_hooks()
    
    mean_logit_diff = sum(logit_differences) / len(logit_differences)
    print(f"Mean Correct Softmax Prob of the target token: {mean_logit_diff:.6f}")
    print(f"Circuit size: {len(active_nodes)} nodes")
    print(f"Number of samples: {len(logit_differences)}")
    del factual_model, counterfactual_model
    torch.cuda.empty_cache()
    return mean_logit_diff

def load_torch_file(file_path):
    """Load a torch file and return the list of active nodes."""
    try:
        data = torch.load(file_path)   
        if isinstance(data, dict) and 'nodes_in_graph' in data:
            nodes_in_graph = data['nodes_in_graph']
            src_nodes = data.get('src_nodes', [])      
            active_indices = torch.where(nodes_in_graph)[0]            
            active_nodes = [src_nodes[i] for i in active_indices if i < len(src_nodes)]
            src_nodes_len= len(src_nodes)
            return active_nodes,src_nodes_len,src_nodes,data['cfg']
        else:
            print(f"File {file_path} does not contain expected structure")
            return []
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return []

def calculate_total_nodes_edges(file_path):
    active_nodes, src_len, src_nodes,cfg = load_torch_file(file_path)
    head_dim = cfg['d_model']//cfg['n_heads']
    mlp_dim = cfg['d_model']
    total_count =0
    print("ACTIVE NODES: ", len(active_nodes))
    for node in active_nodes:
        if "h" in node:
            total_count += head_dim
        elif "m" in node:
            total_count += mlp_dim
    return total_count

""" Version of calcularting total nodes and edges weight without using the nodes_list in the file but just dimension information. 
Use inputted active_nodes list from predicted circuit"""
def calculate_total_nodes_edges_no_file(file_path,active_nodes):
    _, src_len, src_nodes,cfg = load_torch_file(file_path)
    head_dim = cfg['d_model']//cfg['n_heads']
    mlp_dim = cfg['d_model']
    total_count =0
    for node in active_nodes:
        if "h" in node:
            total_count += head_dim
        elif "m" in node:
            total_count += mlp_dim
    return total_count

def process_single_reconstruction(args):
    """Helper function to process a single reconstruction file."""
    reconstruction, model_name, task_name, device = args
    file_path = f"Gemma_MCQA/{reconstruction}_edges.pt"
    active_nodes, src_len, src_nodes,cfg = load_torch_file(file_path)
    print(f"Processing {reconstruction}: {len(active_nodes)} active nodes")
    score = demonstrate_counterfactual_patching_fast(active_nodes, model_name, task_name, device=device)
    return reconstruction, (len(active_nodes), score)

def test_groud_truth_performance(file_path, model_name, full=False,task_name="ioi"):
    if not full: 
        active_nodes, src_len, src_nodes,cfg = load_torch_file(file_path)
        logit_val = demonstrate_counterfactual_patching_fast(active_nodes, model_name, task_name, device="cpu")
        return logit_val
    else: 
        # scores = []
        # reconstruction_nums = [0.001, 0.002, 0.005, 0.02, 0.1, 0.5]
        # for reconstruction in reconstruction_nums:
        #     file_path = f"Llama_MCQA/{reconstruction}_edges.pt"
        #     active_nodes, src_len, src_nodes= load_torch_file(file_path)
        #     print("ACTIVE NODES: ", active_nodes)
        #     scores.append((len(active_nodes), demonstrate_counterfactual_patching_fast(active_nodes,model_name,"mcqa",device="cuda")))
        # print("FINAL SCORES: ", scores)
        # print("TOTAL LENGHT: ", src_len)
        scores = []
        # import json 
        # with open("gemma_mcqa_optimal_circuit_23.json","r") as f:
        #     complete_lists= json.load(f)
        #     c_2 = complete_lists["nodes"]

def test_predicted_circuit(active_nodes_list,model_name,task_name="ioi"): 
    active_nodes_len = len(active_nodes_list)
    logit_val = demonstrate_counterfactual_patching_fast(active_nodes_list,model_name,task_name,device="cpu")
    return logit_val
        
# test_groud_truth_performance("ground_truth_large_circuits/GPT_IOI/0.02_edges.pt","gpt2-small",full=False)
# print(calculate_total_nodes_edges("ground_truth_large_circuits/Llama_MCQA/0.001_edges.pt"))