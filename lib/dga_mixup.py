#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np


DEFAULT_MECHANISM_EDGES = {
    u"低温过热": [u"中温过热"],
    u"中温过热": [u"低温过热", u"高温过热"],
    u"高温过热": [u"中温过热"],
    u"局部放电": [u"低能放电"],
    u"低能放电": [u"局部放电", u"高能放电"],
    u"高能放电": [u"低能放电"],
    u"正常": [],
}


def _one_hot(labels, num_classes):
    targets = np.zeros((len(labels), num_classes), dtype=np.float32)
    targets[np.arange(len(labels)), labels.astype(np.int64)] = 1.0
    return targets


def _build_phy_scores(label_names, same_score, adjacent_score):
    num_classes = len(label_names)
    scores = np.zeros((num_classes, num_classes), dtype=np.float64)
    label_to_id = {label: idx for idx, label in enumerate(label_names)}

    for label, idx in label_to_id.items():
        scores[idx, idx] = same_score
        for neighbor in DEFAULT_MECHANISM_EDGES.get(label, []):
            if neighbor in label_to_id:
                scores[idx, label_to_id[neighbor]] = adjacent_score

    return scores


def dga_client_anchor_mixup(
        features,
        labels,
        label_names,
        user_groups,
        client_ref_ratio=0.7,
        eta=1.0,
        delta=0.5,
        lambda_x_min=0.65,
        lambda_y_min=0.75,
        same_score=1.0,
        adjacent_score=0.7,
        beta_alpha=2.0,
        bottom_k=0,
        eps=1e-8,
        seed=1234):
    """Generate DGA mixup samples inside each client after partitioning."""
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(seed)

    num_classes = len(label_names)
    phy_scores = _build_phy_scores(label_names, same_score, adjacent_score)
    soft_targets = _one_hot(labels, num_classes)

    aug_features = []
    aug_labels = []
    aug_soft_targets = []
    new_user_groups = {}
    summaries = []
    next_index = len(labels)

    for user_idx in sorted(user_groups.keys()):
        idxs = np.asarray(user_groups[user_idx], dtype=np.int64)
        if len(idxs) == 0:
            new_user_groups[user_idx] = idxs
            continue

        client_labels = labels[idxs]
        present_classes = np.sort(np.unique(client_labels).astype(np.int64))
        class_counts = np.zeros(num_classes, dtype=np.int64)
        for class_id in present_classes:
            class_counts[class_id] = int(np.sum(client_labels == class_id))

        max_count = int(class_counts[present_classes].max())
        n_ref = int(np.ceil(float(client_ref_ratio) * max_count))
        quotas = np.zeros(num_classes, dtype=np.int64)
        candidate_classes = present_classes
        if int(bottom_k) > 0 and len(present_classes) > int(bottom_k):
            candidate_classes = np.asarray(
                sorted(present_classes, key=lambda class_id: class_counts[class_id])[:int(bottom_k)],
                dtype=np.int64,
            )
        for class_id in candidate_classes:
            quotas[class_id] = int(np.ceil(float(eta) * max(0, n_ref - class_counts[class_id])))

        class_indices = {}
        for class_id in present_classes:
            class_indices[int(class_id)] = idxs[client_labels == class_id]

        client_aug_indices = []
        for anchor in present_classes:
            quota = int(quotas[anchor])
            if quota <= 0:
                continue

            donor_weights = phy_scores[anchor].copy()
            present_mask = np.zeros(num_classes, dtype=np.float64)
            present_mask[present_classes] = 1.0
            donor_weights *= present_mask
            donor_weights *= np.power(class_counts.astype(np.float64) + eps, -float(delta))
            if donor_weights.sum() <= 0:
                donor_weights = np.zeros(num_classes, dtype=np.float64)
                donor_weights[anchor] = 1.0
            donor_probs = donor_weights / donor_weights.sum()
            donor_classes = np.where(donor_probs > 0)[0]
            donor_probs = donor_probs[donor_classes]
            donor_probs = donor_probs / donor_probs.sum()

            anchor_indices = class_indices[int(anchor)]
            for _ in range(quota):
                donor = int(rng.choice(donor_classes, p=donor_probs))
                donor_indices = class_indices.get(donor, anchor_indices)
                anchor_idx = int(rng.choice(anchor_indices))
                donor_idx = int(rng.choice(donor_indices))

                lam = float(rng.beta(beta_alpha, beta_alpha))
                lambda_x = max(lam, float(lambda_x_min))
                lambda_y = max(lambda_x, float(lambda_y_min))

                mixed_feature = (
                    lambda_x * features[anchor_idx]
                    + (1.0 - lambda_x) * features[donor_idx]
                )
                mixed_target = np.zeros(num_classes, dtype=np.float32)
                mixed_target[anchor] += lambda_y
                mixed_target[donor] += (1.0 - lambda_y)

                aug_features.append(mixed_feature.astype(np.float32))
                aug_labels.append(anchor)
                aug_soft_targets.append(mixed_target)
                client_aug_indices.append(next_index)
                next_index += 1

        if len(client_aug_indices) > 0:
            new_user_groups[user_idx] = np.concatenate(
                [idxs, np.asarray(client_aug_indices, dtype=np.int64)]
            )
        else:
            new_user_groups[user_idx] = idxs

        summaries.append({
            "user": int(user_idx),
            "n_ref": n_ref,
            "original_counts": class_counts,
            "quotas": quotas,
            "num_augmented": int(len(client_aug_indices)),
        })

    if len(aug_features) == 0:
        augmented_features = features
        augmented_labels = labels
        augmented_soft_targets = soft_targets
    else:
        augmented_features = np.vstack([features, np.vstack(aug_features).astype(np.float32)])
        augmented_labels = np.concatenate([labels, np.asarray(aug_labels, dtype=np.int64)])
        augmented_soft_targets = np.vstack([
            soft_targets,
            np.vstack(aug_soft_targets).astype(np.float32),
        ])

    return {
        "features": augmented_features,
        "labels": augmented_labels,
        "soft_targets": augmented_soft_targets,
        "user_groups": new_user_groups,
        "summary": {
            "num_augmented": int(len(augmented_labels) - len(labels)),
            "client_summaries": summaries,
        },
    }


def _same_class_knn_neighbors(features, class_indices, k):
    if len(class_indices) <= 1:
        return {}

    class_features = features[class_indices]
    distances = (
        ((class_features[:, None, :] - class_features[None, :, :]) ** 2)
        .sum(axis=2)
    )
    np.fill_diagonal(distances, np.inf)
    neighbor_count = min(int(k), len(class_indices) - 1)
    neighbors = {}
    for local_pos, sample_idx in enumerate(class_indices):
        nearest_local = np.argsort(distances[local_pos])[:neighbor_count]
        neighbors[int(sample_idx)] = class_indices[nearest_local]
    return neighbors


def dga_client_intra_class_scale_mixup(
        features,
        labels,
        label_names,
        user_groups,
        soft_targets=None,
        scale=1.0,
        knn=5,
        beta_alpha=2.0,
        seed=1234):
    """Scale each client's local data with same-class KNN mixup."""
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    rng = np.random.RandomState(seed)

    num_classes = len(label_names)
    if soft_targets is None:
        base_soft_targets = _one_hot(labels, num_classes)
    else:
        base_soft_targets = np.asarray(soft_targets, dtype=np.float32)
    scale = float(scale)
    if scale <= 1.0:
        return {
            "features": features,
            "labels": labels,
            "soft_targets": base_soft_targets,
            "user_groups": user_groups,
            "summary": {
                "scale": scale,
                "num_augmented": 0,
                "client_summaries": [],
            },
        }

    aug_features = []
    aug_labels = []
    aug_soft_targets = []
    new_user_groups = {}
    summaries = []
    next_index = len(labels)

    for user_idx in sorted(user_groups.keys()):
        idxs = np.asarray(user_groups[user_idx], dtype=np.int64)
        if len(idxs) == 0:
            new_user_groups[user_idx] = idxs
            continue

        client_labels = labels[idxs]
        present_classes = np.sort(np.unique(client_labels).astype(np.int64))
        quotas = np.zeros(num_classes, dtype=np.int64)
        skipped_singletons = []
        client_aug_indices = []

        for class_id in present_classes:
            class_indices = idxs[client_labels == class_id]
            class_count = len(class_indices)
            quota = int(np.floor((scale - 1.0) * class_count))
            if quota <= 0:
                continue
            if class_count <= 1:
                skipped_singletons.append(int(class_id))
                continue

            quotas[class_id] = quota
            neighbors = _same_class_knn_neighbors(features, class_indices, knn)
            for _ in range(quota):
                anchor_idx = int(rng.choice(class_indices))
                donor_candidates = neighbors.get(anchor_idx)
                if donor_candidates is None or len(donor_candidates) == 0:
                    continue
                donor_idx = int(rng.choice(donor_candidates))

                lam = float(rng.beta(beta_alpha, beta_alpha))
                mixed_feature = (
                    lam * features[anchor_idx]
                    + (1.0 - lam) * features[donor_idx]
                )
                mixed_target = np.zeros(num_classes, dtype=np.float32)
                mixed_target[class_id] = 1.0

                aug_features.append(mixed_feature.astype(np.float32))
                aug_labels.append(int(class_id))
                aug_soft_targets.append(mixed_target)
                client_aug_indices.append(next_index)
                next_index += 1

        if len(client_aug_indices) > 0:
            new_user_groups[user_idx] = np.concatenate(
                [idxs, np.asarray(client_aug_indices, dtype=np.int64)]
            )
        else:
            new_user_groups[user_idx] = idxs

        summaries.append({
            "user": int(user_idx),
            "scale": scale,
            "original_size": int(len(idxs)),
            "num_augmented": int(len(client_aug_indices)),
            "quotas": quotas,
            "skipped_singletons": skipped_singletons,
        })

    if len(aug_features) == 0:
        augmented_features = features
        augmented_labels = labels
        augmented_soft_targets = base_soft_targets
    else:
        augmented_features = np.vstack([features, np.vstack(aug_features).astype(np.float32)])
        augmented_labels = np.concatenate([labels, np.asarray(aug_labels, dtype=np.int64)])
        augmented_soft_targets = np.vstack([
            base_soft_targets,
            np.vstack(aug_soft_targets).astype(np.float32),
        ])

    return {
        "features": augmented_features,
        "labels": augmented_labels,
        "soft_targets": augmented_soft_targets,
        "user_groups": new_user_groups,
        "summary": {
            "scale": scale,
            "num_augmented": int(len(augmented_labels) - len(labels)),
            "client_summaries": summaries,
        },
    }


def format_client_mixup_summary(summary, label_names, max_clients=20):
    lines = [
        "DGA client anchor mixup: generated={}".format(summary["num_augmented"])
    ]
    for item in summary["client_summaries"][:max_clients]:
        pieces = []
        for idx, label in enumerate(label_names):
            if item["original_counts"][idx] > 0 or item["quotas"][idx] > 0:
                pieces.append(
                    "{}:{}+{}".format(
                        label,
                        int(item["original_counts"][idx]),
                        int(item["quotas"][idx]),
                    )
                )
        lines.append(
            "  user {} n_ref={}: {}".format(
                item["user"] + 1,
                item["n_ref"],
                ", ".join(pieces),
            )
        )
    if len(summary["client_summaries"]) > max_clients:
        lines.append("  ...")
    return "\n".join(lines)


def format_scale_mixup_summary(summary, label_names, max_clients=20):
    lines = [
        "DGA client intra-class scale mixup: scale={}, generated={}".format(
            summary["scale"], summary["num_augmented"]
        )
    ]
    for item in summary["client_summaries"][:max_clients]:
        pieces = []
        for idx, label in enumerate(label_names):
            if item["quotas"][idx] > 0:
                pieces.append("{}:+{}".format(label, int(item["quotas"][idx])))
        skipped = ""
        if len(item["skipped_singletons"]) > 0:
            skipped = " skipped_singletons={}".format(item["skipped_singletons"])
        lines.append(
            "  user {} size={} +{}: {}{}".format(
                item["user"] + 1,
                item["original_size"],
                item["num_augmented"],
                ", ".join(pieces),
                skipped,
            )
        )
    if len(summary["client_summaries"]) > max_clients:
        lines.append("  ...")
    return "\n".join(lines)
