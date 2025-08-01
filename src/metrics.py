# -----------------------------------------------------------------------------
# Author: Camilo Chacón Sartori
# Date: 17-10-2024
#
# This file is part of OptiPattern.
#
# Copyright (c) [2024] Camilo Chacón Sartori

import networkx as nx
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from collections import defaultdict

def format_scientific(x):
    if x == 0:
        return "0"
    else:
        return "{:.0e}".format(x)

def read_sequence_from_file(file_path):
    with open(file_path, 'r') as f:
        sequence = f.readline().strip()
    return sequence

def compute_runs_decomposition(S):
    runs = []
    n = len(S)
    if n == 0:
        return runs
    current_letter = S[0]
    start = 0
    for i in range(1, n):
        if S[i] != current_letter:
            runs.append((current_letter, start, i - start, start, i-1))  # Added end position
            current_letter = S[i]
            start = i
    runs.append((current_letter, start, n - start, start, n-1))  # Added end position
    return runs

def distance_next(runs, S):
    n = len(S)
    if n == 0:
        return []
    
    # Precompute positions of each letter in S
    from collections import defaultdict
    letter_positions = defaultdict(list)
    for idx, letter in enumerate(S):
        letter_positions[letter].append(idx)
    
    distances = []
    for run in runs:
        letter, start, length, start_pos, end_pos = run
        positions = letter_positions[letter]
        next_occurrence = None
        
        # Find the next occurrence of the same letter after the current run
        for pos in positions:
            if pos > end_pos:
                next_occurrence = pos
                break
        
        if next_occurrence is not None:
            distance = (next_occurrence - end_pos) / n
        else:
            distance = 1.0  # No next occurrence
        
        distances.append(distance)
    
    return distances

def local_density(runs, S):
    n = len(S)
    if n == 0:
        return []
    
    # Precompute frequency of each letter in S
    from collections import defaultdict
    freq = defaultdict(int)
    for letter in S:
        freq[letter] += 1
    
    densities = []
    for run in runs:
        letter = run[0]  # Get the letter of the current run
        density = freq[letter] / n  # Normalized frequency
        densities.append(density)
    
    return densities

def calculate_metrics(path_file):
    sequence = read_sequence_from_file(path_file)
    runs = compute_runs_decomposition(sequence)
    max_run_len = max(r[2] for r in runs) if runs else 1
    norm_lengths = [r[2]/max_run_len for r in runs]
    distance = distance_next(runs,sequence)
    density = local_density(runs, sequence)
    
    
    groups = defaultdict(list) 
    for i, (letter, start, length, _, _) in enumerate(runs):
        groups[letter].append((i, start, length))

    competition = [0] * len(runs)
    opportunity = [None] * len(runs)
    for letter, group in groups.items():
        group_sorted = sorted(group, key=lambda x: x[1])
        for i, (run_id, start, length) in enumerate(group_sorted):
            if i == 0:
                competition[run_id] = 1
            if i < len(group_sorted) - 1:
                next_run_start = group_sorted[i+1][1]
                gap = next_run_start - start
                opp = 1/(1+gap) if gap >= 0 else 1
                opportunity[run_id] = opp
            else:
                opportunity[run_id] = 1 

    # Convertimos listas a arrays para facilitar la normalización

    arr_opp = np.array(opportunity).reshape(-1, 1)
    arr_comp = np.array(competition).reshape(-1, 1)


    # Normalizamos con MinMaxScaler (valores entre 0 y 1)
    scaler = MinMaxScaler()

    opportunity_scaled = scaler.fit_transform(arr_opp).flatten()
    competition_scaled = scaler.fit_transform(arr_comp).flatten()



    combined = [norm * opp for norm, opp in zip(norm_lengths, opportunity_scaled)]

    # Construcción final de las métricas
    metrics = []
    for i, (letter, start, length, _, _)  in enumerate(runs):
        metrics.append([
            i,
            #length,
            "{:.3f}".format(norm_lengths[i]),
            #"{:.2f}".format(competition_scaled[i]),
            "{:.3f}".format(opportunity_scaled[i]),
            #"{:.3f}".format(combined[i]),
            "{:.3f}".format(distance[i]),
            "{:.3f}".format(density[i]),
            #format_scientific(norm_lengths[i]),
            #format_scientific(competition_scaled[i]),
            #format_scientific(opportunity_scaled[i]),
            #format_scientific(combined_scaled[i])
        ])

    results = [",".join(map(str, sublist)) for sublist in metrics]
    return "\n".join(results)
