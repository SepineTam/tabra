#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (C) 2026 - Present Song Tan, Inc. All Rights Reserved
#
# @Author : Song Tan
# @Email  : sepinetam@gmail.com
# @File   : tabra/models/estimate/kernels/reghdfe.py

import numpy as np

def _remove_singletons(fe_arrays, n):
    """Iteratively remove singleton observations."""
    mask = np.ones(n, dtype=bool)
    changed = True
    while changed:
        changed = False
        for fe_arr in fe_arrays:
            sub = fe_arr[mask]
            counts = np.bincount(sub)
            # Find categories with only 1 obs
            singletons = np.where(counts == 1)[0]
            if len(singletons) > 0:
                singleton_mask = np.isin(sub, singletons)
                # Map back to original indices
                orig_indices = np.where(mask)[0]
                for idx in orig_indices[singleton_mask]:
                    mask[idx] = False
                changed = True
    return mask


def _map_partial_out(y_vec, X, fe_arrays, tolerance=1e-8, max_iter=10000):
    """Method of Alternating Projections to partial out fixed effects.

    Uses Symmetric Kaczmarz transform (forward + backward pass per iteration).
    """
    n, k = X.shape
    n_fe = len(fe_arrays)

    # Precompute group indices for each FE dimension
    group_indices = []
    for fe_arr in fe_arrays:
        cats = np.unique(fe_arr)
        idx_map = {}
        for c in cats:
            idx_map[c] = np.where(fe_arr == c)[0]
        group_indices.append(idx_map)

    # Working copies
    y_work = y_vec.copy()
    X_work = X.copy()

    # MAP iteration with Symmetric Kaczmarz
    converged = False
    for iteration in range(max_iter):
        y_old = y_work.copy()
        X_old = X_work.copy()

        # Forward pass
        for dim_idx in range(n_fe):
            idx_map = group_indices[dim_idx]
            for c, idx in idx_map.items():
                y_work[idx] -= y_work[idx].mean()
                for j in range(k):
                    X_work[idx, j] -= X_work[idx, j].mean()

        # Backward pass
        for dim_idx in range(n_fe - 1, -1, -1):
            idx_map = group_indices[dim_idx]
            for c, idx in idx_map.items():
                y_work[idx] -= y_work[idx].mean()
                for j in range(k):
                    X_work[idx, j] -= X_work[idx, j].mean()

        # Check convergence on y
        max_diff = max(np.max(np.abs(y_work - y_old)), np.max(np.abs(X_work - X_old), initial=0.0))
        if max_diff < tolerance:
            converged = True
            break

    if not converged:
        raise ValueError("Fixed-effect absorption did not converge")
    return y_work, X_work


def _compute_df_a(fe_arrays, cluster=None, vce=None, fe_names=None):
    """Compute degrees of freedom absorbed by fixed effects.

    For single FE: K (reghdfe counts all categories).
    For two FE: uses connected components of bipartite graph.
    For >2 FE: uses pairwise approximation.

    Note: cluster nesting does NOT affect df_a for model statistics
    (R², MSE, etc.). It only affects test df via df_r_test.
    """
    n_fe = len(fe_arrays)
    if n_fe == 0:
        return 0

    K = [len(np.unique(arr)) for arr in fe_arrays]

    if n_fe == 1:
        return K[0]

    if n_fe == 2:
        M = _count_connected_components(fe_arrays[0], fe_arrays[1])
        return K[0] + K[1] - M

    # Multi-way: pairwise approximation
    df_a = K[0]
    for j in range(1, n_fe):
        M_max = 1
        for i in range(j):
            M_ij = _count_connected_components(fe_arrays[i], fe_arrays[j])
            M_max = max(M_max, M_ij)
        df_a += K[j] - M_max

    return df_a


def _count_connected_components(fe1, fe2):
    """Count connected components in bipartite graph between two FE dimensions.

    Uses BFS on the adjacency structure.
    """
    n = len(fe1)
    cats1 = np.unique(fe1)
    cats2 = np.unique(fe2)

    # Map to 0-based indices
    map1 = {c: i for i, c in enumerate(cats1)}
    map2 = {c: i for i, c in enumerate(cats2)}
    n1, n2 = len(cats1), len(cats2)

    # Build adjacency: for each cat1, list of connected cat2
    adj_1_to_2 = [set() for _ in range(n1)]
    adj_2_to_1 = [set() for _ in range(n2)]
    for i in range(n):
        c1 = map1[fe1[i]]
        c2 = map2[fe2[i]]
        adj_1_to_2[c1].add(c2)
        adj_2_to_1[c2].add(c1)

    # BFS to find connected components
    visited_1 = np.zeros(n1, dtype=bool)
    visited_2 = np.zeros(n2, dtype=bool)
    n_components = 0

    for start in range(n1):
        if visited_1[start]:
            continue
        n_components += 1
        # BFS
        queue = [('1', start)]
        visited_1[start] = True
        while queue:
            side, node = queue.pop(0)
            if side == '1':
                for nb in adj_1_to_2[node]:
                    if not visited_2[nb]:
                        visited_2[nb] = True
                        queue.append(('2', nb))
            else:
                for nb in adj_2_to_1[node]:
                    if not visited_1[nb]:
                        visited_1[nb] = True
                        queue.append(('1', nb))

    return n_components
