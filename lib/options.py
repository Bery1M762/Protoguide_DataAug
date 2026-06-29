#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import argparse


def args_parser():
    parser = argparse.ArgumentParser()

    # federated arguments (Notation for the arguments followed from paper)
    parser.add_argument('--rounds', type=int, default=100,
                        help="number of rounds of training")
    parser.add_argument('--num_users', type=int, default=20,
                        help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.04,
                        help='the fraction of clients: C')
    parser.add_argument('--train_ep', type=int, default=1,
                        help="the number of local episodes: E")
    parser.add_argument('--local_bs', type=int, default=4,
                        help="local batch size: B")
    parser.add_argument('--lr', type=float, default=0.01,
                        help='learning rate')
    parser.add_argument('--momentum', type=float, default=0.5,
                        help='SGD momentum (default: 0.5)')

    # model arguments
    parser.add_argument('--model', type=str, default='cnn', help='model name')
    parser.add_argument('--alg', type=str, default='fedproto', help="algorithms (fedproto, fedproto_geo)")
    parser.add_argument('--mode', type=str, default='task_heter', help="mode")
    parser.add_argument('--num_channels', type=int, default=1, help="number \
                        of channels of imgs")
    parser.add_argument('--norm', type=str, default='batch_norm',
                        help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32,
                        help="number of filters for conv nets -- 32 for \
                        mini-imagenet, 64 for omiglot.")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than \
                        strided convolutions")

    # other arguments
    parser.add_argument('--data_dir', type=str, default='../data/', help="directory of dataset")
    parser.add_argument('--dataset', type=str, default='mnist', help="name \
                        of dataset")
    parser.add_argument('--dga_data_path', type=str, default='datahandle/initcial_threechanels.xlsx',
                        help="path of DGA fault dataset, supports .xlsx or .gz")
    parser.add_argument('--dga_test_ratio', type=float, default=0.2,
                        help="test ratio for DGA excel dataset")
    parser.add_argument('--dga_hidden_dim', type=int, default=64,
                        help="hidden dimension for DGA MLP")
    parser.add_argument('--dga_proto_dim', type=int, default=50,
                        help="prototype dimension for DGA MLP/CNN")
    parser.add_argument('--dga_mixup', type=int, default=0,
                        help="enable anchor-dominant DGA mixup for training data")
    parser.add_argument('--mix_ratio', '--dga_mixup_client_ref_ratio',
                        dest='dga_mixup_client_ref_ratio', type=float, default=0.7,
                        help="client-scope target ratio relative to each client's largest local class")
    parser.add_argument('--mix_k', '--dga_mixup_client_bottom_k',
                        dest='dga_mixup_client_bottom_k', type=int, default=0,
                        help="only augment the K smallest local classes per client; <=0 means all classes below target")
    parser.add_argument('--mix_eta', '--dga_mixup_eta',
                        dest='dga_mixup_eta', type=float, default=1.0,
                        help="DGA mixup gap fill ratio")
    parser.add_argument('--mix_scale', '--dga_mixup_scale',
                        dest='dga_mixup_scale', type=float, default=1.0,
                        help="second-stage local scale factor after client-balance mixup")
    parser.add_argument('--mix_knn', '--dga_mixup_knn',
                        dest='dga_mixup_knn', type=int, default=5,
                        help="K nearest same-class candidates for second-stage DGA gas mixup")
    parser.add_argument('--dga_mixup_delta', type=float, default=0.5,
                        help="DGA mixup donor rarity exponent")
    parser.add_argument('--dga_mixup_lambda_x_min', type=float, default=0.65,
                        help="minimum feature mixup weight for the anchor sample")
    parser.add_argument('--dga_mixup_lambda_y_min', type=float, default=0.75,
                        help="minimum soft-label mixup weight for the anchor class")
    parser.add_argument('--dga_mixup_same_score', type=float, default=1.0,
                        help="physical similarity score for same-class DGA mixup")
    parser.add_argument('--dga_mixup_adjacent_score', type=float, default=0.7,
                        help="physical similarity score for adjacent DGA fault classes")
    parser.add_argument('--dga_mixup_beta_alpha', type=float, default=2.0,
                        help="alpha parameter for symmetric Beta distribution in DGA mixup")
    parser.add_argument('--dga_mixup_use_soft_label', type=int, default=1,
                        help="use generated soft targets for DGA mixup classification loss")
    parser.add_argument('--par', '--partition', dest='partition', type=str, default='nway',
                        help="data partition method: nway or dir")
    parser.add_argument('--alpha', '--dir', '--dir_alpha', dest='dir_alpha', type=float, default=0.5,
                        help="Dirichlet alpha for non-IID partition")
    parser.add_argument('--dir_min', '--dir_min_size', dest='dir_min_size', type=int, default=1,
                        help="minimum training samples per client for Dirichlet partition")
    parser.add_argument('--num_classes', type=int, default=10, help="number \
                        of classes")
    parser.add_argument('--gpu', default=0, help="To use cuda, set \
                        to a specific GPU ID. Default set to use CPU.")
    parser.add_argument('--optimizer', type=str, default='sgd', help="type \
                        of optimizer")
    parser.add_argument('--iid', type=int, default=0,
                        help='Default set to IID. Set to 0 for non-IID.')
    parser.add_argument('--unequal', type=int, default=0,
                        help='whether to use unequal data splits for  \
                        non-i.i.d setting (use 0 for equal splits)')
    parser.add_argument('--stopping_rounds', type=int, default=10,
                        help='rounds of early stopping')
    parser.add_argument('--verbose', type=int, default=1, help='verbose')
    parser.add_argument('--seed', type=int, default=1234, help='random seed')
    parser.add_argument('--test_ep', type=int, default=10, help="num of test episodes for evaluation")

    # Local arguments
    parser.add_argument('--ways', type=int, default=3, help="num of classes")
    parser.add_argument('--shots', type=int, default=100, help="num of shots")
    parser.add_argument('--train_shots_max', type=int, default=110, help="num of shots")
    parser.add_argument('--test_shots', type=int, default=15, help="num of shots")
    parser.add_argument('--stdev', type=int, default=2, help="stdev of ways")
    parser.add_argument('--ld', type=float, default=1, help="weight of proto loss")
    parser.add_argument('--ft_round', type=int, default=10, help="round of fine tuning")
    parser.add_argument('--proto_agg', type=str, default='mean',
                        help="global prototype aggregation: mean or mutiple")
    parser.add_argument('--proto_beta', type=float, default=1.0,
                        help="beta for reliability prototype aggregation")
    # FedProto-Geometric (New arguments)
    parser.add_argument('--lambda_weight', type=float, default=0.5,
                        help="lambda for geometric mean of weights (default: 0.5)")
    parser.add_argument('--tau_softmax', type=float, default=1.0,
                        help="tau temperature for quality softmax (default: 1.0)")
    parser.add_argument('--global_dist_steps', type=int, default=100,
                        help="optimization steps for global distribution in round 1 (default: 100)")
    args = parser.parse_args()
    return args
