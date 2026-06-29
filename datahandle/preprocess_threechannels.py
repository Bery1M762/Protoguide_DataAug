#!/usr/bin/env python
# -*- coding: utf-8 -*-
from pathlib import Path

import numpy as np
import pandas as pd


GAS_COLUMNS = ["H2", "CH4", "C2H6", "C2H4", "C2H2"]
EPS = 1e-8


def _off_diagonal_row_mean(matrix):
    mask = ~np.eye(matrix.shape[0], dtype=bool)
    return matrix[mask].reshape(matrix.shape[0], matrix.shape[0] - 1).mean(axis=1)


def build_three_channel_features(gases):
    g = np.asarray(gases, dtype=np.float64)

    denom = g[:, None] + g[None, :] + EPS
    ratio_matrix = g[:, None] / denom
    ratio_features = _off_diagonal_row_mean(ratio_matrix)

    gap_matrix = np.log1p(np.abs(g[:, None] - g[None, :]))
    gap_max = gap_matrix.max()
    if gap_max > 0:
        gap_matrix = gap_matrix / gap_max
    gap_features = _off_diagonal_row_mean(gap_matrix)

    max_gas = g.max()
    if max_gas > 0:
        coexist_matrix = (g[:, None] * g[None, :]) / (max_gas ** 2)
    else:
        coexist_matrix = np.zeros((len(g), len(g)), dtype=np.float64)
    coexist_features = _off_diagonal_row_mean(coexist_matrix)

    return np.concatenate([ratio_features, gap_features, coexist_features])


def preprocess(input_path, output_path):
    df = pd.read_excel(input_path)
    df = df.dropna()

    feature_df = df[GAS_COLUMNS].apply(pd.to_numeric, errors="coerce")
    label_series = df.iloc[:, -1]
    valid_rows = feature_df.notna().all(axis=1) & label_series.notna()
    feature_df = feature_df.loc[valid_rows]
    label_series = label_series.loc[valid_rows]

    features = np.vstack([build_three_channel_features(row) for row in feature_df.to_numpy()])
    output_columns = (
        [f"R_{col}" for col in GAS_COLUMNS]
        + [f"G_{col}" for col in GAS_COLUMNS]
        + [f"B_{col}" for col in GAS_COLUMNS]
    )

    output_df = pd.DataFrame(features, columns=output_columns)
    output_df[df.columns[-1]] = label_series.to_numpy()
    output_df.to_excel(output_path, index=False)
    return output_df


if __name__ == "__main__":
    current_dir = Path(__file__).resolve().parent
    input_file = current_dir / "initialdata.xlsx"
    output_file = current_dir / "initcial_threechanels.xlsx"
    result = preprocess(input_file, output_file)
    print("Saved {} rows and {} columns to {}".format(result.shape[0], result.shape[1], output_file))
