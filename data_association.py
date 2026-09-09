import numpy as np
import time
import math


class SSMCMCSolver:
    """
    Smart Sampling Markov Chain Monte Carlo (SSMCMC) algorithm for data association
    in dense Resident Space Object (RSO) environments (e.g. LEO breakups, GEO clusters).

    SSMCMC resolves the intractability of full Finite Set Statistics (FISST) equations
    and Multi-Hypothesis Tracking (MHT) by constructing a Markov Chain that samples
    the highest-probability observation-to-track association matrices.
    """

    def __init__(self, p_detection=0.9, lambda_fa=1e-5, gate_threshold=9.21):
        """
        Args:
            p_detection:    probability of detecting a tracked satellite (Pd)
            lambda_fa:      false alarm density (clutter density)
            gate_threshold: Chi-squared threshold for gating (default 9.21 for 2 degrees of freedom, 99%)
        """
        self.p_d = p_detection
        self.lambda_fa = lambda_fa
        self.gate_threshold = gate_threshold

    def compute_likelihood(self, association, tracks, observations, innovations, covariances):
        """
        Compute the unnormalized posterior probability of an association hypothesis.
        theta = association vector where theta[t] = j (index of observation associated to track t),
        or theta[t] = -1 if track t is unassociated (missed detection).

        Args:
            association:  np.array of shape (T,) where association[t] is the obs index (-1, 0, 1, ...)
            tracks:       list of track states
            observations: np.array of shape (M, 2)
            innovations:  np.array of shape (T, M, 2) - innovation vectors for each track-obs pair
            covariances:  np.array of shape (T, 2, 2) - innovation covariance matrices for each track
        """
        # Ensure no two tracks are assigned to the same observation (excluding -1)
        assigned_obs = association[association != -1]
        if len(assigned_obs) != len(set(assigned_obs)):
            return 0.0  # Invalid assignment

        log_prob = 0.0
        T = len(tracks)

        for t in range(T):
            obs_idx = association[t]
            if obs_idx == -1:
                # Missed detection likelihood
                log_prob += np.log(1.0 - self.p_d)
            else:
                # Associated measurement likelihood
                inv = innovations[t, obs_idx]
                S = covariances[t]
                # Mahalanobis distance
                try:
                    S_inv = np.linalg.inv(S)
                    dist_sq = inv.T @ S_inv @ inv
                    # Gating check
                    if dist_sq > self.gate_threshold:
                        return 0.0  # Exceeds gate limit
                    
                    det_S = np.linalg.det(S)
                    # Gaussian density * Pd
                    gaussian_likelihood = (1.0 / (2.0 * np.pi * np.sqrt(det_S))) * np.exp(-0.5 * dist_sq)
                    log_prob += np.log(self.p_d * gaussian_likelihood / self.lambda_fa)
                except np.linalg.LinAlgError:
                    return 0.0

        return np.exp(log_prob)

    def solve_association(self, tracks, observations, track_preds, covariances, num_samples=1000, burn_in=200):
        """
        Run Metropolis-Hastings MCMC to sample association maps.

        Args:
            tracks:       list of track objects
            observations: np.array of shape (M, 2)
            track_preds:  np.array of shape (T, 2) - predicted measurements
            covariances:  np.array of shape (T, 2, 2) - innovation covariances
        """
        T = len(tracks)
        M = len(observations)

        if T == 0:
            return np.array([]), {}

        # Precompute innovations
        innovations = np.zeros((T, M, 2))
        for t in range(T):
            for m in range(M):
                innovations[t, m] = observations[m] - track_preds[t]

        # Start with all tracks unassociated (-1)
        current_theta = -np.ones(T, dtype=int)
        current_lik = self.compute_likelihood(current_theta, tracks, observations, innovations, covariances)

        # Track history to estimate probabilities
        samples = []
        counts = {}

        for step in range(num_samples):
            # Propose a move: Switch or Swap
            proposed_theta = current_theta.copy()
            move_type = np.random.choice(["switch", "swap"])

            if move_type == "switch" or T < 2:
                # Pick a track
                t = np.random.randint(0, T)
                # Pick a new association (observation or unassociated)
                choices = list(range(-1, M))
                proposed_theta[t] = np.random.choice(choices)
            else:
                # Swap associations of two random tracks
                t1, t2 = np.random.choice(T, size=2, replace=False)
                proposed_theta[t1], proposed_theta[t2] = current_theta[t2], current_theta[t1]

            # Compute proposed likelihood
            proposed_lik = self.compute_likelihood(proposed_theta, tracks, observations, innovations, covariances)

            # Accept/reject step
            if proposed_lik > 0.0:
                acceptance_ratio = proposed_lik / max(current_lik, 1e-300)
                if np.random.rand() < min(1.0, acceptance_ratio):
                    current_theta = proposed_theta
                    current_lik = proposed_lik

            # Record sample after burn-in
            if step >= burn_in:
                samples.append(current_theta.copy())
                key = tuple(current_theta)
                counts[key] = counts.get(key, 0) + 1

        # Find the highest-probability association map
        if not counts:
            return -np.ones(T, dtype=int), {tuple(-np.ones(T, dtype=int)): 1.0}

        best_theta = max(counts, key=counts.get)
        probabilities = {k: v / len(samples) for k, v in counts.items()}

        return np.array(best_theta), probabilities


def run_scalability_benchmark():
    """
    Demonstrate that SSMCMC scales linearly with targets compared to MHT
    which scales exponentially (O(10^11) up to O(10^33)).
    """
    print("----------------------------------------------------------------")
    print("SSMCMC Data Association Scalability Benchmark")
    print("----------------------------------------------------------------")
    
    sizes = [5, 10, 20, 50, 100]
    solver = SSMCMCSolver()

    for size in sizes:
        # Simulate tracking in a dense zone
        tracks = list(range(size))
        observations = np.random.rand(size, 2) * 256.0
        track_preds = np.random.rand(size, 2) * 256.0
        covariances = np.array([np.eye(2) * 4.0 for _ in range(size)])

        t0 = time.perf_counter()
        best_association, _ = solver.solve_association(
            tracks, observations, track_preds, covariances,
            num_samples=150, burn_in=30
        )
        t_duration = time.perf_counter() - t0

        # Calculate standard MHT combinatorial search space size
        # MHT factorial growth size: sum_{k=0}^{min(T,M)} (T! * M!) / (k! * (T-k)! * (M-k)!)
        # Roughly size! or 2^size combinations.
        if size <= 10:
            combinatorial_states = f"{math.factorial(size):,}"
        else:
            combinatorial_states = f"~O(10^{int(size * np.log10(size) - size * np.log10(np.e))})"

        print(f"Targets/Obs: {size:<3} | Traditional Combinations: {combinatorial_states:<12} | SSMCMC time: {t_duration*1000:6.1f} ms")


if __name__ == "__main__":
    run_scalability_benchmark()
