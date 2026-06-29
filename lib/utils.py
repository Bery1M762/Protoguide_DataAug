#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import gzip
import copy
import torch
import pickle
from torch.utils.data import Dataset
import os
from pathlib import Path
from torchvision import datasets, transforms
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal, mnist_noniid_lt
from sampling import femnist_iid, femnist_noniid, femnist_noniid_unequal, femnist_noniid_lt
from sampling import cifar_iid, cifar100_noniid, cifar10_noniid, cifar100_noniid_lt, cifar10_noniid_lt
import femnist
import numpy as np
import scipy.linalg
from torch.nn.functional import softmax as torch_softmax

trans_cifar10_train = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                               std=[0.229, 0.224, 0.225])])
trans_cifar10_val = transforms.Compose([transforms.ToTensor(),
                                        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                             std=[0.229, 0.224, 0.225])])
trans_cifar100_train = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(),
                                          transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                                               std=[0.267, 0.256, 0.276])])
trans_cifar100_val = transforms.Compose([transforms.ToTensor(),
                                         transforms.Normalize(mean=[0.507, 0.487, 0.441],
                                                              std=[0.267, 0.256, 0.276])])


def _resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return (Path(__file__).resolve().parents[1] / path).resolve()


def _load_dga_excel(data_path, test_ratio=0.2, seed=1234, args=None):
    import pandas as pd

    df = pd.read_excel(data_path)
    df = df.dropna()
    feature_df = df.iloc[:, :-1].apply(pd.to_numeric, errors='coerce')
    label_series = df.iloc[:, -1]
    valid_rows = feature_df.notna().all(axis=1) & label_series.notna()
    feature_df = feature_df.loc[valid_rows]
    label_series = label_series.loc[valid_rows].astype(str)

    label_names = sorted(label_series.unique().tolist())
    label_to_id = {label: idx for idx, label in enumerate(label_names)}
    features = feature_df.to_numpy(dtype=np.float32)
    labels = label_series.map(label_to_id).to_numpy(dtype=np.int64)

    rng = np.random.RandomState(seed)
    train_indices, test_indices = [], []
    for label in range(len(label_names)):
        label_indices = np.where(labels == label)[0]
        rng.shuffle(label_indices)
        test_count = max(1, int(round(len(label_indices) * test_ratio)))
        if test_count >= len(label_indices):
            test_count = len(label_indices) - 1
        test_indices.extend(label_indices[:test_count])
        train_indices.extend(label_indices[test_count:])

    train_indices = np.array(train_indices, dtype=np.int64)
    test_indices = np.array(test_indices, dtype=np.int64)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    train_features = features[train_indices]
    train_labels = labels[train_indices]
    train_soft_targets = None

    if train_soft_targets is None:
        train_tuple = (train_features, train_labels)
    else:
        train_tuple = (train_features, train_labels, train_soft_targets)

    return {
        'train': train_tuple,
        'test': (features[test_indices], labels[test_indices]),
        'label_names': label_names,
    }


def _load_dga_entry(data_path, args):
    data_path = _resolve_path(data_path)
    if not data_path.exists():
        raise FileNotFoundError('DGA data file not found: {}'.format(data_path))

    if data_path.suffix.lower() in ['.xlsx', '.xls']:
        return _load_dga_excel(data_path, args.dga_test_ratio, args.seed, args)

    if data_path.suffix.lower() == '.gz':
        with gzip.open(data_path, 'rb') as f:
            return pickle.load(f)

    raise ValueError('Unsupported DGA data file: {}'.format(data_path))


class DGADataset(Dataset):
    def __init__(self, entry, mode='train', transform=None):
        self.transform = transform
        data_tuple = entry['train'] if mode == 'train' else entry['test']
        self.data = data_tuple[0]
        self.targets = data_tuple[1]
        self.soft_targets = data_tuple[2] if len(data_tuple) > 2 else None
        self.label_names = entry.get('label_names', None)

        if not isinstance(self.data, torch.Tensor):
            self.data = torch.from_numpy(self.data).float()
        if not isinstance(self.targets, torch.Tensor):
            self.targets = torch.from_numpy(self.targets).long()
        if self.soft_targets is not None and not isinstance(self.soft_targets, torch.Tensor):
            self.soft_targets = torch.from_numpy(self.soft_targets).float()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.targets[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

def get_dataset(args, n_list, k_list):
    """ Returns train and test datasets and a user group which is a dict where
    the keys are the user index and the values are the corresponding data for
    each of those users.
    """
    data_dir = args.data_dir + args.dataset
    if args.dataset == 'mnist':
        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        train_dataset = datasets.MNIST(data_dir, train=True, download=True,
                                       transform=apply_transform)

        test_dataset = datasets.MNIST(data_dir, train=False, download=True,
                                      transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = mnist_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                user_groups = mnist_noniid_unequal(args, train_dataset, args.num_users)
            else:
                # Chose euqal splits for every user
                user_groups, classes_list = mnist_noniid(args, train_dataset, args.num_users, n_list, k_list)
                user_groups_lt = mnist_noniid_lt(args, test_dataset, args.num_users, n_list, k_list, classes_list)
                classes_list_gt = classes_list

    elif args.dataset == 'femnist':
        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))])

        train_dataset = femnist.FEMNIST(args, data_dir, train=True, download=True,
                                        transform=apply_transform)
        test_dataset = femnist.FEMNIST(args, data_dir, train=False, download=True,
                                       transform=apply_transform)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = femnist_iid(train_dataset, args.num_users)
            # print("TBD")
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                # user_groups = mnist_noniid_unequal(train_dataset, args.num_users)
                user_groups = femnist_noniid_unequal(args, train_dataset, args.num_users)
                # print("TBD")
            else:
                # Chose euqal splits for every user
                user_groups, classes_list, classes_list_gt = femnist_noniid(args, args.num_users, n_list, k_list)
                user_groups_lt = femnist_noniid_lt(args, args.num_users, classes_list)

    elif args.dataset == 'cifar10':
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=trans_cifar10_train)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=trans_cifar10_val)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                raise NotImplementedError()
            else:
                # Chose euqal splits for every user
                user_groups, classes_list, classes_list_gt = cifar10_noniid(args, train_dataset, args.num_users, n_list, k_list)
                user_groups_lt = cifar10_noniid_lt(args, test_dataset, args.num_users, n_list, k_list, classes_list)

    elif args.dataset == 'cifar100':
        train_dataset = datasets.CIFAR100(data_dir, train=True, download=True, transform=trans_cifar100_train)
        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True, transform=trans_cifar100_val)

        # sample training data amongst users
        if args.iid:
            # Sample IID user data from Mnist
            user_groups = cifar_iid(train_dataset, args.num_users)
        else:
            # Sample Non-IID user data from Mnist
            if args.unequal:
                # Chose uneuqal splits for every user
                raise NotImplementedError()
            else:
                # Chose euqal splits for every user
                user_groups, classes_list = cifar100_noniid(args, train_dataset, args.num_users, n_list, k_list)
                user_groups_lt = cifar100_noniid_lt(test_dataset, args.num_users, classes_list)

        # ... 在 get_dataset 函数内部 ...
    elif args.dataset == 'dga':
        entry = _load_dga_entry(args.dga_data_path, args)
        train_dataset = DGADataset(entry, mode='train')
        test_dataset = DGADataset(entry, mode='test')
        args.dga_input_dim = int(train_dataset.data.view(train_dataset.data.size(0), -1).size(1))
        if train_dataset.label_names is not None:
            args.num_classes = len(train_dataset.label_names)

        from sampling import dga_noniid, dga_noniid_lt, dga_dirichlet_noniid, dga_dirichlet_lt

        if args.iid:
            raise NotImplementedError('DGA IID not implemented yet')
        elif args.partition in ['dir', 'dirichlet']:
            user_groups, classes_list, classes_list_gt = dga_dirichlet_noniid(
                args, train_dataset, args.num_users, args.dir_alpha
            )
            user_groups_lt = dga_dirichlet_lt(
                args, test_dataset, args.num_users, classes_list, args.dir_alpha
            )
        elif args.partition == 'nway':
            user_groups, classes_list, classes_list_gt = dga_noniid(args, train_dataset, args.num_users, n_list, k_list)
            user_groups_lt = dga_noniid_lt(args, test_dataset, args.num_users, n_list, k_list, classes_list)
        else:
            raise ValueError('Unsupported DGA partition: {}'.format(args.partition))

        if int(getattr(args, 'dga_mixup', 0)):
            from dga_mixup import (
                dga_client_anchor_mixup,
                dga_client_intra_class_scale_mixup,
                format_client_mixup_summary,
                format_scale_mixup_summary,
            )

            mixup_result = dga_client_anchor_mixup(
                train_dataset.data.cpu().numpy(),
                train_dataset.targets.cpu().numpy(),
                train_dataset.label_names,
                user_groups,
                client_ref_ratio=getattr(args, 'dga_mixup_client_ref_ratio', 0.7),
                eta=getattr(args, 'dga_mixup_eta', 1.0),
                delta=getattr(args, 'dga_mixup_delta', 0.5),
                lambda_x_min=getattr(args, 'dga_mixup_lambda_x_min', 0.65),
                lambda_y_min=getattr(args, 'dga_mixup_lambda_y_min', 0.75),
                same_score=getattr(args, 'dga_mixup_same_score', 1.0),
                adjacent_score=getattr(args, 'dga_mixup_adjacent_score', 0.7),
                beta_alpha=getattr(args, 'dga_mixup_beta_alpha', 2.0),
                bottom_k=getattr(args, 'dga_mixup_client_bottom_k', 0),
                seed=getattr(args, 'seed', 1234),
            )
            train_dataset.data = torch.from_numpy(mixup_result['features']).float()
            train_dataset.targets = torch.from_numpy(mixup_result['labels']).long()
            train_dataset.soft_targets = torch.from_numpy(mixup_result['soft_targets']).float()
            user_groups = mixup_result['user_groups']
            print(format_client_mixup_summary(mixup_result['summary'], train_dataset.label_names))

            if float(getattr(args, 'dga_mixup_scale', 1.0)) > 1.0:
                scale_result = dga_client_intra_class_scale_mixup(
                    train_dataset.data.cpu().numpy(),
                    train_dataset.targets.cpu().numpy(),
                    train_dataset.label_names,
                    user_groups,
                    soft_targets=train_dataset.soft_targets.cpu().numpy()
                    if train_dataset.soft_targets is not None else None,
                    scale=getattr(args, 'dga_mixup_scale', 1.0),
                    knn=getattr(args, 'dga_mixup_knn', 5),
                    beta_alpha=getattr(args, 'dga_mixup_beta_alpha', 2.0),
                    seed=getattr(args, 'seed', 1234) + 1,
                )
                train_dataset.data = torch.from_numpy(scale_result['features']).float()
                train_dataset.targets = torch.from_numpy(scale_result['labels']).long()
                train_dataset.soft_targets = torch.from_numpy(scale_result['soft_targets']).float()
                user_groups = scale_result['user_groups']
                print(format_scale_mixup_summary(scale_result['summary'], train_dataset.label_names))

    return train_dataset, test_dataset, user_groups, user_groups_lt, classes_list, classes_list_gt

def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w)
    for key in w[0].keys():
        if key[0:4] != '....':
            for i in range(1, len(w)):
                w_avg[0][key] += w[i][key]
            # w_avg[0][key] = torch.true_divide(w_avg[0][key], len(w))
            w_avg[0][key] = torch.div(w_avg[0][key], len(w))
            for i in range(1, len(w)):
                w_avg[i][key] = w_avg[0][key]
    return w_avg

def average_weights_sem(w, n_list):
    """
    Returns the average of the weights.
    """
    k = 2
    model_dict = {}
    for i in range(k):
        model_dict[i] = []

    idx = 0
    for i in n_list:
        if i< np.mean(n_list):
            model_dict[0].append(idx)
        else:
            model_dict[1].append(idx)
        idx += 1

    ww = copy.deepcopy(w)
    for cluster_id in model_dict.keys():
        model_id_list = model_dict[cluster_id]
        w_avg = copy.deepcopy(w[model_id_list[0]])
        for key in w_avg.keys():
            for j in range(1, len(model_id_list)):
                w_avg[key] += w[model_id_list[j]][key]
            w_avg[key] = torch.true_divide(w_avg[key], len(model_id_list))
            # w_avg[key] = torch.div(w_avg[key], len(model_id_list))
        for model_id in model_id_list:
            for key in ww[model_id].keys():
                ww[model_id][key] = w_avg[key]

    return ww

def average_weights_per(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w)
    for key in w[0].keys():
        if key[0:2] != 'fc':
            for i in range(1, len(w)):
                w_avg[0][key] += w[i][key]
            w_avg[0][key] = torch.true_divide(w_avg[0][key], len(w))
            # w_avg[0][key] = torch.div(w_avg[0][key], len(w))
            for i in range(1, len(w)):
                w_avg[i][key] = w_avg[0][key]
    return w_avg

def average_weights_het(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w)
    for key in w[0].keys():
        if key[0:4] != 'fc2.':
            for i in range(1, len(w)):
                w_avg[0][key] += w[i][key]
            # w_avg[0][key] = torch.true_divide(w_avg[0][key], len(w))
            w_avg[0][key] = torch.div(w_avg[0][key], len(w))
            for i in range(1, len(w)):
                w_avg[i][key] = w_avg[0][key]
    return w_avg

def agg_func(protos):
    """
    Returns the average of the weights.
    """

    for [label, proto_list] in protos.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            protos[label] = proto / len(proto_list)
        else:
            protos[label] = proto_list[0]

    return protos


def agg_func_stats(protos):
    """
    Computes local prototypes with count, compactness and mask for reliability aggregation.
    """
    proto_stats = {}
    for label, proto_list in protos.items():
        features = torch.stack([proto.data for proto in proto_list], dim=0)
        prototype = features.mean(dim=0)
        compactness = (features - prototype).pow(2).sum(dim=1).mean()
        proto_stats[label] = {
            'proto': prototype,
            'count': features.size(0),
            'compactness': compactness,
            'mask': True,
        }
    return proto_stats


def proto_aggregation(local_protos_list):
    agg_protos_label = dict()
    for idx in local_protos_list:
        local_protos = local_protos_list[idx]
        for label in local_protos.keys():
            if label in agg_protos_label:
                agg_protos_label[label].append(local_protos[label])
            else:
                agg_protos_label[label] = [local_protos[label]]

    for [label, proto_list] in agg_protos_label.items():
        if len(proto_list) > 1:
            proto = 0 * proto_list[0].data
            for i in proto_list:
                proto += i.data
            agg_protos_label[label] = [proto / len(proto_list)]
        else:
            agg_protos_label[label] = [proto_list[0].data]

    return agg_protos_label


def proto_aggregation_reliability(local_proto_stats_list, beta):
    agg_protos_label = dict()
    for idx in local_proto_stats_list:
        local_stats = local_proto_stats_list[idx]
        for label, stats in local_stats.items():
            if not stats.get('mask', False):
                continue

            count = float(stats['count'])
            compactness = stats['compactness']
            reliability = count / (count + float(beta)) / (1.0 + compactness)
            weighted_proto = stats['proto'].data * reliability

            if label in agg_protos_label:
                agg_protos_label[label]['proto_sum'] += weighted_proto
                agg_protos_label[label]['weight_sum'] += reliability
            else:
                agg_protos_label[label] = {
                    'proto_sum': weighted_proto,
                    'weight_sum': reliability,
                }

    global_protos = {}
    for label, item in agg_protos_label.items():
        weight_sum = item['weight_sum']
        if torch.is_tensor(weight_sum):
            weight_sum_value = weight_sum.item()
        else:
            weight_sum_value = weight_sum

        if weight_sum_value > 0:
            global_protos[label] = [item['proto_sum'] / weight_sum]

    return global_protos


def aggregate_global_protos(args, local_protos):
    if args.proto_agg == 'mean':
        return proto_aggregation(local_protos)
    if args.proto_agg in ['mutiple', 'reliability']:
        return proto_aggregation_reliability(local_protos, args.proto_beta)
    raise ValueError('Unsupported prototype aggregation: {}'.format(args.proto_agg))


def exp_details(args):
    print('\nExperimental details:')
    print(f'    Model     : {args.model}')
    print(f'    Optimizer : {args.optimizer}')
    print(f'    Learning  : {args.lr}')
    print(f'    Global Rounds   : {args.rounds}\n')

    print('    Federated parameters:')
    if args.iid:
        print('    IID')
    else:
        print('    Non-IID')
    print(f'    Fraction of users  : {args.frac}')
    print(f'    Local Batch size   : {args.local_bs}')
    print(f'    Local Epochs       : {args.train_ep}\n')
    return


def _matrix_sqrt(A):
    """
    计算矩阵A的平方根 (A^{1/2})。
    使用Scipy在CPU上计算，因为PyTorch的sqrtm可能不可用或不稳定。
    """
    # A必须是numpy array
    # .real 是为了处理浮点数精度问题可能导致的微小虚部
    sqrt_A = scipy.linalg.sqrtm(A.cpu().detach().numpy()).real
    return torch.tensor(sqrt_A, device=A.device, dtype=A.dtype)
def _wasserstein_2_squared(mu1, cov1, mu2, cov2):
    """
    计算两个高斯分布 N(mu1, cov1) 和 N(mu2, cov2) 之间的 Wasserstein-2 距离的平方。
    W2^2(N1, N2) = ||mu1 - mu2||_2^2 + Tr(cov1 + cov2 - 2 * (cov1^{1/2} cov2 cov1^{1/2})^{1/2})

    我们使用更稳定的形式：
    Tr(cov1 + cov2 - 2 * (cov2^{1/2} cov1 cov2^{1/2})^{1/2})
    """

    # ||mu1 - mu2||_2^2
    term_mean = torch.sum((mu1 - mu2) ** 2)

    try:
        # (cov2^{1/2}
        sqrt_cov2 = _matrix_sqrt(cov2)

        # (cov2^{1/2} cov1 cov2^{1/2})
        cov_prod = sqrt_cov2 @ cov1 @ sqrt_cov2

        # (cov2^{1/2} cov1 cov2^{1/2})^{1/2}
        sqrt_cov_prod = _matrix_sqrt(cov_prod)

        # Tr(cov1 + cov2 - 2 * ...)
        term_cov = torch.trace(cov1 + cov2 - 2 * sqrt_cov_prod)

        # 处理数值不稳定性导致的负trace
        if term_cov < 0:
            term_cov = torch.tensor(0.0, device=mu1.device)

    except Exception as e:
        # 如果矩阵平方根失败（例如奇异矩阵）
        print(f"警告: Wasserstein 距离计算失败，回退。 错误: {e}")
        term_cov = torch.trace(cov1 + cov2) # 忽略交叉项
        if term_cov < 0:
             term_cov = torch.tensor(0.0, device=mu1.device)

    return term_mean + term_cov

def proto_aggregation_weighted(local_protos_list, agg_weights):
    """
    使用预先计算的权重 (agg_weights) 来聚合原型。
    agg_weights 是一个字典 {idx: weight}
    """
    agg_protos_label = dict()

    # 1. 收集所有客户端的原型和对应的权重
    for idx in local_protos_list:
        local_protos = local_protos_list[idx]
        weight = agg_weights.get(idx, 0) # 如果没有权重，默认为0

        if weight > 0:
            for label in local_protos.keys():
                if label in agg_protos_label:
                    # 存储 (原型, 权重) 元组
                    agg_protos_label[label].append((local_protos[label], weight))
                else:
                    agg_protos_label[label] = [(local_protos[label], weight)]

    # 2. 执行加权平均
    for [label, proto_weight_list] in agg_protos_label.items():
        if len(proto_weight_list) > 0:

            # 初始化加权和与权重和
            proto_sum = 0.0 * proto_weight_list[0][0].data # 保证shape和device正确
            weight_sum = 0.0

            for (proto, weight) in proto_weight_list:
                proto_sum += proto.data * weight
                weight_sum += weight

            if weight_sum > 0:
                agg_protos_label[label] = [proto_sum / weight_sum]
            else:
                # 理论上不应该发生，但作为保险
                agg_protos_label[label] = [proto_weight_list[0][0].data]
        else:
             pass # 该类别没有收到任何有权重的原型

    return agg_protos_label
