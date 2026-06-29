import copy, sys
import time
import numpy as np
from tqdm import tqdm
import torch
from tensorboardX import SummaryWriter
import random
import torch.utils.model_zoo as model_zoo
from pathlib import Path

# Check if scipy is available for DCT
try:
    from scipy.fftpack import dct, idct
except ImportError:
    print("Error: scipy is required for DCT operations. Please install it.")
    sys.exit(1)

lib_dir = (Path(__file__).parent / ".." / "lib").resolve()
if str(lib_dir) not in sys.path:
    sys.path.insert(0, str(lib_dir))
mod_dir = (Path(__file__).parent / ".." / "lib" / "models").resolve()
if str(mod_dir) not in sys.path:
    sys.path.insert(0, str(mod_dir))

from resnet import resnet18
from options import args_parser
from update import LocalUpdate, save_protos, LocalTest, test_inference_new_het_lt
from models import CNNMnist, CNNFemnist
import torch.optim as optim
from utils import get_dataset, average_weights, exp_details, proto_aggregation, agg_func, \
                  average_weights_per, average_weights_sem, \
                  _wasserstein_2_squared, proto_aggregation_weighted
from torch.nn.functional import softmax as torch_softmax

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
    'resnet101': 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth',
    'resnet152': 'https://download.pytorch.org/models/resnet152-b121ed2d.pth',
}

# --------------------------------------------------------------------------------
# DCT Helper Functions
# --------------------------------------------------------------------------------

def dct_transform_and_compress(protos, compression_rate=0.0):
    """
    Apply DCT to prototypes and compress them by keeping only low-frequency coefficients.
    
    Args:
        protos (dict): Dictionary {label: proto_vector (tensor)}
        compression_rate (float): Rate of coefficients to DISCARD (0.0 means keep all, 0.8 means keep 20%).
                                  If > 0, we keep the top (1-compression_rate) low-freq coefficients.
    
    Returns:
        dct_protos (dict): Dictionary {label: compressed_numpy_array}
        shapes (dict): Dictionary {label: original_shape} to help reconstruction if needed
    """
    dct_protos = {}
    shapes = {}
    
    for label, proto_tensor in protos.items():
        # Ensure proto is on CPU numpy
        if isinstance(proto_tensor, torch.Tensor):
            proto_np = proto_tensor.detach().cpu().numpy()
        else:
            proto_np = proto_tensor
            
        # Handle shape: DCT is usually applied on the last axis or flattened.
        # Prototypes are typically 1D vectors [embedding_dim].
        # If they are [1, embedding_dim], we flatten.
        original_shape = proto_np.shape
        flat_proto = proto_np.flatten()
        shapes[label] = original_shape
        
        # Apply DCT (Type 2, Orthogonal normalization)
        proto_dct = dct(flat_proto, type=2, norm='ortho')
        
        # Compression
        if compression_rate > 0:
            # Keep top (1-compression_rate) coefficients (low frequency are at start index 0)
            length = len(proto_dct)
            keep_len = int(length * (1 - compression_rate))
            if keep_len < 1: 
                keep_len = 1
            
            # Truncate (or zero out, but to save space we truncate)
            # The receiver knows the target total length from config or protocol, 
            # but for simplicity let's return the truncated array.
            compressed_proto = proto_dct[:keep_len]
        else:
            compressed_proto = proto_dct
            
        dct_protos[label] = compressed_proto
        
    return dct_protos, shapes

def idct_reconstruct(dct_protos, shapes, target_length=None):
    """
    Reconstruct prototypes from DCT coefficients.
    
    Args:
        dct_protos (dict): {label: compressed_numpy_array}
        shapes (dict): {label: original_shape}
        target_length (int, optional): The expected length of the full vector. 
                                       If provided, used for zero-padding.
    
    Returns:
        reconstructed_protos (dict): {label: proto_tensor (on CPU)}
    """
    reconstructed_protos = {}
    
    for label, compressed_proto in dct_protos.items():
        original_shape = shapes[label] if shapes is not None and label in shapes else None
        
        if target_length is None and original_shape is not None:
             target_length = np.prod(original_shape)
        
        current_len = len(compressed_proto)
        
        # Zero-pad if needed (if compressed)
        if target_length and current_len < target_length:
            padded_proto = np.zeros(target_length)
            padded_proto[:current_len] = compressed_proto
            full_dct = padded_proto
        else:
            full_dct = compressed_proto
            
        # Apply IDCT
        proto_reconstructed = idct(full_dct, type=2, norm='ortho')
        
        # Reshape if needed
        if original_shape is not None:
            proto_reconstructed = proto_reconstructed.reshape(original_shape)
            
        reconstructed_protos[label] = torch.tensor(proto_reconstructed, dtype=torch.float)
        
    return reconstructed_protos

# --------------------------------------------------------------------------------
# Federated Logic with DCT
# --------------------------------------------------------------------------------

def FedProto_DCT(args, train_dataset, test_dataset, user_groups, user_groups_lt, local_model_list, classes_list):
    log_path = '../tensorboard/'+ args.dataset +'_fedproto_dct_' + str(args.ways) + 'w' + str(args.shots) + 's' + str(args.stdev) + 'e_' + str(args.num_users) + 'u_' + str(args.rounds) + 'r'
    summary_writer = SummaryWriter(log_path)
    print(f"Logging to {log_path}")

    global_protos = [] # Spatial domain, for loss calculation
    idxs_users = np.arange(args.num_users)
    train_loss, train_accuracy = [], []

    COMPRESSION_DISCARD_RATE = 0.1
    print(f"DCT Compression: Discarding {COMPRESSION_DISCARD_RATE*100}% of high-frequency coefficients (Keeping {100*(1-COMPRESSION_DISCARD_RATE)}%)")

    # Store proto shapes (assuming consistent across rounds/clients for same label)
    # In real scenario, server knows shape. We'll learn it from first upload.
    global_proto_shapes = {} 
    proto_vector_length = 0

    for round in tqdm(range(args.rounds)):
        local_weights, local_losses = [], []
        
        # Container for frequency domain protos from clients
        # {idx: {label: dct_numpy_array}}
        local_dct_protos_collection = {} 

        print(f'\n | Global Training Round : {round + 1} |\n')

        proto_loss = 0
        for idx in idxs_users:
            local_model = LocalUpdate(args=args, dataset=train_dataset, idxs=user_groups[idx])
            
            # 1. Local Training
            # Returns: w, loss, acc, protos (list of protos per label)
            w, loss, acc, protos = local_model.update_weights_het(
                args, idx, global_protos, model=copy.deepcopy(local_model_list[idx]), global_round=round
            )
            
            # 2. Local Aggregation (Spatial) before DCT
            # agg_func returns {label: mean_proto_tensor}
            mean_protos = agg_func(protos)
            
            # 3. DCT Transform & Compression
            # We compress local protos before "sending" (storing in list)
            compressed_protos, shapes = dct_transform_and_compress(mean_protos, compression_rate=COMPRESSION_DISCARD_RATE)
            
            # Update global shapes info if needed
            for l, s in shapes.items():
                if l not in global_proto_shapes:
                    global_proto_shapes[l] = s
                    proto_vector_length = np.prod(s)

            local_dct_protos_collection[idx] = compressed_protos

            local_weights.append(copy.deepcopy(w))
            local_losses.append(copy.deepcopy(loss['total']))

            summary_writer.add_scalar('Train/Loss/user' + str(idx + 1), loss['total'], round)
            summary_writer.add_scalar('Train/Acc/user' + str(idx + 1), acc, round)
            proto_loss += loss['2']

        # Update local model weights (if needed, FedProto doesn't aggregate weights in task_heter)
        if args.mode == 'model_heter':
             # Simple weight averaging logic for model_heter (from federated_main.py)
            local_weights_list = local_weights
            for idx in idxs_users:
                local_model = copy.deepcopy(local_model_list[idx])
                local_model.load_state_dict(local_weights_list[idx], strict=True)
                local_model_list[idx] = local_model
        
        # 4. Server Aggregation (Frequency Domain)
        # Aggregating DCT coefficients directly. 
        # DCT(A) + DCT(B) = DCT(A+B), so Avg(DCTs) = DCT(Avg).
        
        # Re-organize to {label: [list of dct_arrays]}
        agg_dct_protos_dict = {}
        for idx, client_dct_protos in local_dct_protos_collection.items():
            for label, dct_arr in client_dct_protos.items():
                if label not in agg_dct_protos_dict:
                    agg_dct_protos_dict[label] = []
                agg_dct_protos_dict[label].append(dct_arr)
        
        # Average
        global_dct_protos = {}
        for label, dct_list in agg_dct_protos_dict.items():
            if len(dct_list) > 0:
                # Assuming all are same length (truncated to same length)
                # Stack and mean
                stacked = np.stack(dct_list)
                mean_dct = np.mean(stacked, axis=0)
                global_dct_protos[label] = mean_dct
        
        # 5. Client IDCT Reconstruction
        # In simulation, we reconstruct once and pass to all (or per client if unequal shapes? 
        # FedProto assumes same embedding dim usually).
        
        global_protos_reconstructed = idct_reconstruct(
            global_dct_protos, 
            global_proto_shapes, 
            target_length=proto_vector_length
        )
        
        # Convert back to format needed for update_weights_het: {label: [tensor]} (list of tensors)
        # Or just {label: [tensor]}?
        # update_weights_het expects global_protos[label][0] access style:
        #   proto_new[i, :] = global_protos[label.item()][0].data
        # So we wrap in list.
        global_protos = {}
        for label, tensor in global_protos_reconstructed.items():
            global_protos[label] = [tensor.to(args.device)]

        loss_avg = sum(local_losses) / len(local_losses)
        train_loss.append(loss_avg)

    # Final Testing
    acc_list_l, acc_list_g, loss_list = test_inference_new_het_lt(args, local_model_list, test_dataset, classes_list, user_groups_lt, global_protos)
    print('For all users (with protos), mean of test acc is {:.5f}, std of test acc is {:.5f}'.format(np.mean(acc_list_g),np.std(acc_list_g)))
    print('For all users (w/o protos), mean of test acc is {:.5f}, std of test acc is {:.5f}'.format(np.mean(acc_list_l), np.std(acc_list_l)))

    # Save protos
    if args.dataset == 'mnist':
        save_protos(args, local_model_list, test_dataset, user_groups_lt)


if __name__ == '__main__':
    start_time = time.time()
    
    args = args_parser()
    exp_details(args)
    
    # Device setup
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.device == 'cuda':
        torch.cuda.set_device(args.gpu)
        torch.cuda.manual_seed(args.seed)
        torch.manual_seed(args.seed)
    else:
        torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    
    # Dataset
    # Copied from federated_main.py logic to ensure same setup
    n_list = np.random.randint(max(2, args.ways - args.stdev), min(args.num_classes, args.ways + args.stdev + 1), args.num_users)
    if args.dataset == 'mnist':
        k_list = np.random.randint(args.shots - args.stdev + 1 , args.shots + args.stdev - 1, args.num_users)
    elif args.dataset == 'cifar10':
        k_list = np.random.randint(args.shots - args.stdev + 1 , args.shots + args.stdev + 1, args.num_users)
    elif args.dataset =='cifar100':
        k_list = np.random.randint(args.shots, args.shots + 1, args.num_users)
    elif args.dataset == 'femnist':
        k_list = np.random.randint(args.shots - args.stdev + 1 , args.shots + args.stdev + 1, args.num_users)

    train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt = get_dataset(args, n_list, k_list)
    
    # Model Initialization
    local_model_list = []
    for i in range(args.num_users):
        # Logic copied from federated_main.py
        if args.dataset == 'mnist':
            if args.mode == 'model_heter':
                if i<7: args.out_channels = 18
                elif i>=7 and i<14: args.out_channels = 20
                else: args.out_channels = 22
            else:
                args.out_channels = 20
            local_model = CNNMnist(args=args)

        elif args.dataset == 'femnist':
            if args.mode == 'model_heter':
                if i<7: args.out_channels = 18
                elif i>=7 and i<14: args.out_channels = 20
                else: args.out_channels = 22
            else:
                args.out_channels = 20
            local_model = CNNFemnist(args=args)

        elif args.dataset == 'cifar100' or args.dataset == 'cifar10':
            if args.mode == 'model_heter':
                if i<10: args.stride = [1,4]
                else: args.stride = [2,2]
            else:
                args.stride = [2, 2]
            resnet = resnet18(args, pretrained=False, num_classes=args.num_classes)
            # Try loading weights
            try:
                initial_weight = model_zoo.load_url(model_urls['resnet18'])
                local_model = resnet
                initial_weight_1 = local_model.state_dict()
                for key in initial_weight.keys():
                    if key[0:3] == 'fc.' or key[0:5]=='conv1' or key[0:3]=='bn1':
                        initial_weight[key] = initial_weight_1[key]
                local_model.load_state_dict(initial_weight)
            except Exception as e:
                print(f"Warning: Could not load pretrained weights: {e}")
                local_model = resnet
        
        local_model.to(args.device)
        local_model.train()
        local_model_list.append(local_model)

    # Run FedProto DCT
    FedProto_DCT(args, train_dataset, test_dataset, user_groups, user_groups_lt, local_model_list, classes_list)