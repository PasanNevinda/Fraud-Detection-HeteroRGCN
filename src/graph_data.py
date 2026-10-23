import gc

import numpy as np
import pandas as pd
import torch
import torch_geometric
from torch_geometric.data import HeteroData

import glob
import os


def get_edgelists(edge_list_directory="../data/"):
  '''
    return a list that contain all the edge list files
  '''
  pattern = os.path.join(edge_list_directory, "transaction-*_edges.csv")
  files = sorted(glob.glob(pattern))   # sorted -> deterministic node indexing across train/test runs
  return files


def _get_node_idx(original_node_to_id, node_type, node, node_index_ptr):
  """
  node: original tabular data cell value ( here it represent a node)
  node_index: given pyg index value for that node
  node_index_ptr: keey track of maximum index value + 1 for a node_type
  """
  if node_type in original_node_to_id:
    if node in original_node_to_id[node_type]:
      node_index = original_node_to_id[node_type][node]
    else:
      node_index = node_index_ptr
      original_node_to_id[node_type][node] = node_index_ptr
      node_index_ptr += 1
  else:
    original_node_to_id[node_type] = {}
    node_index = node_index_ptr
    original_node_to_id[node_type][node] = node_index_ptr
    node_index_ptr += 1
    
  return node_index, original_node_to_id, node_index_ptr





def create_edge_lists(edge_list_path, original_node_to_id):
  """
    take one edgelist file and return edge index list for that relation
    original_node_to_id is a dict that contain mapping between original node id to pyg index
  """
  src_list, dst_list = [], []
  src_ptr, dst_ptr = 0, 0   # hold pyg current maximum pyg index for a node type

  with open(edge_list_path, 'r') as f:
    for i, line in enumerate(f):
      src, dst = line.strip().split(",")

      if i == 0:
        source_type, dest_type = src, dst
        if source_type in original_node_to_id:
          src_ptr = max(original_node_to_id[source_type].values()) + 1
        if dest_type in original_node_to_id:
          dst_ptr = max(original_node_to_id[dest_type].values()) + 1
        continue

      src_index, original_node_to_id, src_ptr = _get_node_idx(original_node_to_id, source_type, src, src_ptr)
      if source_type == dest_type:
        dst_index, original_node_to_id, src_ptr = _get_node_idx(original_node_to_id, dest_type, dst, src_ptr)
      else:
        dst_index, original_node_to_id, dst_ptr = _get_node_idx(original_node_to_id, dest_type, dst, dst_ptr)

      src_list.append(src_index)
      dst_list.append(dst_index)
  
  edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
  rev_edge_index = torch.tensor([dst_list, src_list], dtype=torch.long)
  
  del src_list, dst_list
  gc.collect()

  return edge_index, rev_edge_index, original_node_to_id, source_type, dest_type



# def get_features(node_to_index, feature_file):
#   indices, features, new_nodes = [], [], []
#   max_node_index = max(node_to_index.values())

#   with open(feature_file, 'r') as _file:
#     for line in _file:
#       data = line.strip().split(",")
#       node = data[0]
#       feats = data[1:]
#       features.append(feats)

#       if node not in node_to_index:
#         max_node_index += 1
#         node_to_index[node] = max_node_index
#         new_nodes.append(max_node_index)

#       indices.append(node_to_index[node])

#   features = np.array(features, dtype=np.float32)
#   features = features[np.argsort(indices), :]
  
#   return features, new_nodes


def get_features(node_to_index, feature_file):
    
    df = pd.read_csv(feature_file, header=None)
    df.set_index(0, inplace=True)   # node ID becomes index
    df= df.astype(np.float32)

    # Add any new nodes that appear only in the feature file
    max_idx = max(node_to_index.values()) if node_to_index else -1
    for node_id in df.index:
        if str(node_id) not in node_to_index:
            max_idx += 1
            node_to_index[str(node_id)] = max_idx


    ordered_ids = np.array(
      sorted(node_to_index.keys(), key=lambda k: node_to_index[k])
    ).astype(int)

    df = df.reindex(ordered_ids, fill_value=0)  # Reorder rows and fill missing nodes with zeros

    features_sorted = df.values.astype(np.float32)

    del df
    import gc; gc.collect()

    return features_sorted, []    # new_nodes is no longer required




def construct_graph(edge_files, feature_file="../data/transaction_features.csv", target_node_type="TransactionID"):
  print(f"building graph....\n")

  original_node_to_id = {}

  # build the heterogenious graph
  data = HeteroData()

  for edge_list_path in edge_files:
    edge_index, rev_edge_index, original_node_to_id, source_type, dest_type = create_edge_lists(edge_list_path, original_node_to_id)

    src_type= "Target" if source_type == target_node_type else source_type
    dst_type= "Target" if dest_type == target_node_type else dest_type

    if src_type == "Target" and dst_type == "Target":
      print("Skipping target selp loop in graph (will be added later)\n")
      continue

    forward_relation = f"{src_type} <-> {dst_type}"
    backward_relation = f"{dst_type} <-> {src_type}"

    data[src_type, forward_relation, dst_type].edge_index = edge_index
    data[dst_type, backward_relation, src_type].edge_index = rev_edge_index
    
    print(f"Added {edge_index.shape[1]} edges:  {src_type} <--> {dst_type} from file {edge_list_path}")

    del edge_index, rev_edge_index
    gc.collect()



  print("\nEnd of edge list processing. Now loading features and building graph data object...")

  features, new_nodes = get_features(original_node_to_id[target_node_type], feature_file)

  n_target_nodes = features.shape[0]

  data["Target"].x = torch.from_numpy(features)
  data["Target"].num_nodes = n_target_nodes

  self_edges = torch.arange(n_target_nodes, dtype=torch.long).repeat(2, 1)
  data["Target", "self_loop", "Target"].edge_index = self_edges

  # num node for each other node types
  for node_type, node_map in original_node_to_id.items():
    if node_type == target_node_type:
      continue
    data[node_type].num_nodes = len(node_map)


  target_to_index = original_node_to_id[target_node_type]
  original_node_to_id["Target"] = target_to_index
  del original_node_to_id[target_node_type]

  return data, original_node_to_id




def normalize(x, eps=1e-8):
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False)

    x_norm = (x - mean) / (std + eps)

    return mean, std, x_norm

def read_masked_nodes(masked_nodes_path="../data/test_ids.csv"):
  """
    return a list of masked nodes (test transaction node ids)
  """
  with open(masked_nodes_path, "r") as fh:
      return [line.strip() for line in fh]


def _get_mask(target_to_index, num_nodes, masked_nodes):
    train_mask = np.ones(num_nodes)
    test_mask  = np.zeros(num_nodes)

    for node_id in masked_nodes:
        train_mask[target_to_index[node_id]] = 0
        test_mask[target_to_index[node_id]]  = 1

    return train_mask, test_mask


def get_labels(target_to_index, num_nodes, target_node_type="TransactionID",
               labels_path="../data/actual_labels.csv", masked_nodes_path="../data/test_ids.csv"):
    """
    Returns
    labels     : np.ndarray  shape (n_nodes,)
    train_mask : np.ndarray  shape (n_nodes,)
    test_mask  : np.ndarray  shape (n_nodes,)
    """
    index_to_target = {v: k for k, v in target_to_index.items()}
    user_to_label = pd.read_csv(labels_path).set_index(target_node_type)
    labels = user_to_label.loc[
        map(int, pd.Series(index_to_target)[np.arange(num_nodes)].values)
    ].values.flatten()

    masked_nodes = read_masked_nodes(masked_nodes_path)
    train_mask, test_mask = _get_mask(target_to_index, num_nodes, masked_nodes)

    return labels, train_mask, test_mask

