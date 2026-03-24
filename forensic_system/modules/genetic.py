"""
genetic.py - Genetic Algorithm Timeline Optimizer Module
Reconstructs a logically coherent event sequence from
potentially non-linear, fragmented, or incomplete chat records.

GA Components:
  - Population Initialization
  - Fitness Evaluation (chronological + causal + risk coherence)
  - Selection (Tournament)
  - Crossover (Order Crossover - OX)
  - Mutation (Swap Mutation)
  - Convergence Check
"""

import random
import numpy as np
import pandas as pd
from copy import deepcopy


# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────

GA_CONFIG = {
    "population_size": 50,      # number of candidate sequences per generation
    "max_generations": 100,     # maximum evolution iterations
    "tournament_size": 5,       # candidates compared in tournament selection
    "crossover_rate": 0.85,     # probability of crossover between two parents
    "mutation_rate": 0.15,      # probability of mutation in offspring
    "elite_count": 2,           # top sequences preserved unchanged each gen
    "convergence_threshold": 20 # stop if best fitness unchanged for N gens
}


# ──────────────────────────────────────────────
# STEP 1: POPULATION INITIALIZATION
# ──────────────────────────────────────────────

def initialize_population(n_events, pop_size):
    """
    Create an initial population of random event sequences.
    Each individual is a permutation of event indices [0, 1, ..., n-1].
    """
    population = []

    # Always include the chronological order as first individual
    chronological = list(range(n_events))
    population.append(chronological)

    # Fill the rest with random permutations
    for _ in range(pop_size - 1):
        individual = list(range(n_events))
        random.shuffle(individual)
        population.append(individual)

    return population


# ──────────────────────────────────────────────
# STEP 2: FITNESS FUNCTION
# ──────────────────────────────────────────────

def evaluate_fitness(individual, df):
    """
    Evaluate how good an event sequence is.
    Higher score = better sequence.

    Fitness components:
      1. Chronological consistency  (40%) — timestamps flow forward
      2. Risk coherence             (35%) — high-risk events cluster together
      3. Sender continuity          (25%) — conversations stay coherent
    """
    n = len(individual)
    if n <= 1:
        return 1.0

    chron_score  = 0.0
    risk_score   = 0.0
    sender_score = 0.0

    timestamps   = df["timestamp"].tolist()
    risk_scores  = df["risk_score"].tolist() if "risk_score" in df.columns else [0.5] * n
    senders      = df["sender"].tolist()

    for i in range(n - 1):
        curr_idx = individual[i]
        next_idx = individual[i + 1]

        # ── 1. Chronological consistency ──
        try:
            t_curr = pd.to_datetime(timestamps[curr_idx], errors="coerce")
            t_next = pd.to_datetime(timestamps[next_idx], errors="coerce")
            if pd.notna(t_curr) and pd.notna(t_next):
                if t_next >= t_curr:
                    chron_score += 1.0
                else:
                    # Penalize inversions proportionally to time gap
                    gap = abs((t_curr - t_next).total_seconds())
                    penalty = min(gap / 3600, 1.0)  # normalize to 1 hour
                    chron_score += max(0.0, 1.0 - penalty)
        except Exception:
            chron_score += 0.5  # neutral if unparseable

        # ── 2. Risk coherence ──
        # High-risk events should be near other high-risk events
        r_curr = risk_scores[curr_idx]
        r_next = risk_scores[next_idx]
        risk_similarity = 1.0 - abs(r_curr - r_next)
        risk_score += risk_similarity

        # ── 3. Sender continuity ──
        # Conversations flow better when same sender pairs stay together
        s_curr = senders[curr_idx]
        s_next = senders[next_idx]
        if s_curr == s_next:
            sender_score += 0.6   # same sender continuing
        else:
            sender_score += 1.0   # alternating senders = conversation flow

    # Normalize each component to [0, 1]
    max_pairs = n - 1
    chron_norm  = chron_score  / max_pairs
    risk_norm   = risk_score   / max_pairs
    sender_norm = sender_score / max_pairs

    # Weighted final fitness
    fitness = (
        0.40 * chron_norm +
        0.35 * risk_norm  +
        0.25 * sender_norm
    )

    return round(fitness, 6)


# ──────────────────────────────────────────────
# STEP 3: TOURNAMENT SELECTION
# ──────────────────────────────────────────────

def tournament_selection(population, fitnesses, tournament_size):
    """
    Select one individual via tournament selection.
    Randomly pick `tournament_size` candidates, return the best.
    """
    candidates = random.sample(range(len(population)), tournament_size)
    best = max(candidates, key=lambda i: fitnesses[i])
    return deepcopy(population[best])


# ──────────────────────────────────────────────
# STEP 4: ORDER CROSSOVER (OX)
# ──────────────────────────────────────────────

def order_crossover(parent1, parent2):
    """
    Order Crossover (OX) for permutation-based chromosomes.
    Preserves relative order of events from both parents.
    """
    n = len(parent1)
    if n <= 2:
        return deepcopy(parent1), deepcopy(parent2)

    # Pick two random cut points
    a, b = sorted(random.sample(range(n), 2))

    def ox(p1, p2):
        # Copy segment from p1
        child = [None] * n
        child[a:b+1] = p1[a:b+1]
        copied = set(p1[a:b+1])

        # Fill remaining positions from p2 in order
        fill_vals = [x for x in p2 if x not in copied]
        fill_pos  = [i for i in range(n) if child[i] is None]
        for pos, val in zip(fill_pos, fill_vals):
            child[pos] = val
        return child

    child1 = ox(parent1, parent2)
    child2 = ox(parent2, parent1)
    return child1, child2


# ──────────────────────────────────────────────
# STEP 5: SWAP MUTATION
# ──────────────────────────────────────────────

def swap_mutation(individual):
    """
    Randomly swap two events in the sequence.
    Maintains valid permutation structure.
    """
    individual = deepcopy(individual)
    n = len(individual)
    if n < 2:
        return individual
    i, j = random.sample(range(n), 2)
    individual[i], individual[j] = individual[j], individual[i]
    return individual


# ──────────────────────────────────────────────
# MAIN GENETIC ALGORITHM
# ──────────────────────────────────────────────

def run_genetic_algorithm(df, config=None):
    """
    Run the full Genetic Algorithm to find the optimal event sequence.

    Input:  DataFrame with event records (after triage)
    Output: Reordered DataFrame representing the optimized timeline
            + evolution metadata dict
    """
    if config is None:
        config = GA_CONFIG

    n_events   = len(df)
    pop_size   = config["population_size"]
    max_gen    = config["max_generations"]
    t_size     = config["tournament_size"]
    cx_rate    = config["crossover_rate"]
    mut_rate   = config["mutation_rate"]
    elite_n    = config["elite_count"]
    conv_limit = config["convergence_threshold"]

    # Edge case: single or empty event
    if n_events <= 1:
        df = df.copy()
        df["sequence_order"] = range(len(df))
        return df, {"generations_run": 0, "best_fitness": 1.0, "converged": True}

    # ── Initialize ──
    random.seed(42)
    np.random.seed(42)
    population  = initialize_population(n_events, pop_size)
    best_fitness_history = []
    no_improve_count = 0
    best_individual  = None
    best_fitness     = -1.0

    # ── Evolution Loop ──
    for generation in range(max_gen):

        # Evaluate fitness for all individuals
        fitnesses = [evaluate_fitness(ind, df) for ind in population]

        # Track best
        gen_best_idx     = max(range(pop_size), key=lambda i: fitnesses[i])
        gen_best_fitness = fitnesses[gen_best_idx]

        if gen_best_fitness > best_fitness:
            best_fitness    = gen_best_fitness
            best_individual = deepcopy(population[gen_best_idx])
            no_improve_count = 0
        else:
            no_improve_count += 1

        best_fitness_history.append(best_fitness)

        # ── Convergence Check ──
        if no_improve_count >= conv_limit:
            break

        # ── Elitism: carry top individuals forward ──
        sorted_indices = sorted(range(pop_size), key=lambda i: fitnesses[i], reverse=True)
        new_population = [deepcopy(population[i]) for i in sorted_indices[:elite_n]]

        # ── Generate offspring ──
        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, fitnesses, t_size)
            parent2 = tournament_selection(population, fitnesses, t_size)

            # Crossover
            if random.random() < cx_rate:
                child1, child2 = order_crossover(parent1, parent2)
            else:
                child1, child2 = deepcopy(parent1), deepcopy(parent2)

            # Mutation
            if random.random() < mut_rate:
                child1 = swap_mutation(child1)
            if random.random() < mut_rate:
                child2 = swap_mutation(child2)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

    # ── Build optimized output DataFrame ──
    if best_individual is None:
        best_individual = list(range(n_events))

    optimized_df = df.iloc[best_individual].copy().reset_index(drop=True)
    optimized_df["sequence_order"] = range(len(optimized_df))

    metadata = {
        "generations_run"     : generation + 1,
        "best_fitness"        : round(best_fitness, 6),
        "converged"           : no_improve_count >= conv_limit,
        "fitness_history"     : best_fitness_history,
        "population_size"     : pop_size,
        "crossover_rate"      : cx_rate,
        "mutation_rate"       : mut_rate,
    }

    return optimized_df, metadata
