# Adapted from causRCA d932ab7. Only subsystem RCA evaluation retained.
#%%
import sys, os
from pathlib import Path
project_path = Path(__file__).parents[2]
sys.path.insert(0, str(project_path))

from sklearn.model_selection import StratifiedKFold
import numpy as np
import pandas as pd
import networkx as nx

import eval.rca.helpers_rca_eval as helpers


from causrca.rca_models.unsupervised_rca_models import  CausalPrioTimeRecencyRCA, TimeRecency_BaselineUnsupervisedRCA, PageRankRCA, RandomWalkRCA, Baro
from causrca.utils.utils import seed_everything, get_encoding_dict

# Set random seed for reproducibility
RANDOM_SEED = 42
seed_everything(RANDOM_SEED)  # Set a random seed for reproducibility

# CONFIG PATHS for Datasets
DIG_TWIN_DS_PATH = Path(project_path, "data", "dig_twin")
PROBE_DS_PATH = Path(DIG_TWIN_DS_PATH, "exp_probe")
COOLANT_DS_PATH = Path(DIG_TWIN_DS_PATH, "exp_coolant")
HYDRAULICS_DS_PATH = Path(DIG_TWIN_DS_PATH, "exp_hydraulics")

# Full expert graph path (used when evaluating in 'full' mode)
FULL_EXPERT_GRAPH_PATH = Path(project_path, "data", "expert_graph")

# Load Categorical Encoding Dictionary ones at startup
CATEGORICAL_ENCODING_DICT = get_encoding_dict()

def evaluate_unsupervised_rca_model(model, path: str, mode: str = 'full'):
    """
    Evaluate an unsupervised RCA model.

    :param model: An UnsupervisedRCAModel instance.
    :type model: object
    :param path: Path to the dataset directory.
    :type path: str
    :param mode: Evaluation mode - 'full' uses all nodes, 'sub' uses only relevant nodes.
    :type mode: str
    :return: Dictionary containing evaluation metrics.
    :rtype: dict
    """
    # Get dataset information
    csv_path_to_truth_data, rel_nodes = helpers.load_datasets_truth_data_and_relevant_nodes(path)
    # Use relevant nodes only in 'sub' mode
    if mode != 'sub':
        rel_nodes = None
    
    # Metrics
    all_predictions = []
    correct_at_1 = 0
    correct_at_3 = 0
    correct_at_5 = 0
    
    # For AP@K and MAP@K calculation
    y_true_list = []
    y_pred_list = []
    
    # Evaluate on all runs
    print(f"Evaluating {len(csv_path_to_truth_data)} runs...")
    
    for csv_path, true_data in csv_path_to_truth_data.items():
        diagnosis_time = true_data["run_data"]["diagnosis_at"]
        ground_truth_vars = true_data["manipulatedVars"]
        
        # Make prediction
        prediction = model.predict(
            dataset_csv_path=csv_path,
            diagnosis_time=diagnosis_time,
            relevant_nodes=rel_nodes
        )

        # Ensure prediction is a list and not empty
        if not isinstance(prediction, list) or not prediction:
            continue
        
        # Record prediction details
        all_predictions.append({
            "run": os.path.basename(csv_path),
            "true_manipulated_vars": ground_truth_vars,
            "predicted_order": prediction
        })
        
        # Store for MAP@K calculation
        y_true_list.append(ground_truth_vars)
        y_pred_list.append(prediction)
        
        # Get correct in k counters for the current prediction
        correct_in_k = helpers.get_in_k_counters(
            ground_truth_vars, prediction, max_k=5)
        correct_at_1 += correct_in_k["in_1"]
        correct_at_3 += correct_in_k["in_3"]
        correct_at_5 += correct_in_k["in_5"]

        # NOTE For debugging -> Print true and predicted values
        # print(f"Run: {os.path.basename(csv_path)} | "
        #       f"Correct@1: {correct_at_1}, Correct@3: {correct_at_3}, "
        #       f"Correct@5: {correct_at_5} | True: {ground_truth_vars} | "
        #       f"Predicted: {prediction[:n_true_vars+4]}")
            
    
    # Calculate Precision@K
    total_runs = len(csv_path_to_truth_data)
    prec_at_1 = correct_at_1 / total_runs if total_runs else 0
    prec_at_3 = correct_at_3 / total_runs if total_runs else 0
    prec_at_5 = correct_at_5 / total_runs if total_runs else 0
    
    # Calculate MAP@K
    map_at_1 = helpers.calculate_mapk(y_true_list, y_pred_list, k=1)
    map_at_3 = helpers.calculate_mapk(y_true_list, y_pred_list, k=3)
    map_at_5 = helpers.calculate_mapk(y_true_list, y_pred_list, k=5)
    
    return {
        "prec_at_1": prec_at_1,
        "prec_at_3": prec_at_3,
        "prec_at_5": prec_at_5,
        "map_at_1": map_at_1,
        "map_at_3": map_at_3,
        "map_at_5": map_at_5,
        "all_predictions": all_predictions
    }


