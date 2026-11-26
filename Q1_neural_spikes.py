import random


# General recording parameters
DURATION = 5.0            # Total recording duration [s]
REFRACTORY_PERIOD = 0.002 # Minimum refractory period between spikes [s]


def generate_regular_spikes(duration, mean_isi, noise_std, refractory_period):
    """
    Generates spike times for a regular firing neuron.
    Intervals are based on a fixed mean with small Gaussian noise.
    """
    spike_times = []
    current_time = 0.0

    while current_time < duration:
        # Sample an interval around the fixed mean
        isi = random.gauss(mean_isi, noise_std)

        # Enforce refractory period to prevent negative or overly short intervals
        if isi < refractory_period:
            isi = refractory_period

        current_time = current_time + isi

        if current_time <= duration:
            spike_times.append(round(current_time, 4))

    return spike_times


def generate_irregular_spikes(duration, firing_rate, refractory_period):
    """
    Generates spike times for an irregular firing neuron.
    Simulates a Poisson process by sampling intervals from an exponential distribution.
    """
    spike_times = []
    current_time = 0.0

    while current_time < duration:
        # Exponential distribution with mean firing rate (lambda = firing_rate)
        isi = random.expovariate(firing_rate)

        # Enforce refractory period
        if isi < refractory_period:
            isi = refractory_period

        current_time = current_time + isi

        if current_time <= duration:
            spike_times.append(round(current_time, 4))

    return spike_times


def generate_bursting_spikes(
    duration,
    spikes_per_burst,
    intra_burst_isi,
    inter_burst_isi,
    intra_noise_std,
    inter_noise_std,
    refractory_period
):
    """
    Generates spike times for a bursting neuron.
    Combines short intra-burst intervals with long inter-burst quiet periods.
    """
    spike_times = []
    current_time = 0.0

    while current_time < duration:
        # Step 1: Quiet interval between bursts (Inter-burst interval)
        quiet_interval = random.gauss(inter_burst_isi, inter_noise_std)
        if quiet_interval < refractory_period:
            quiet_interval = refractory_period

        current_time = current_time + quiet_interval

        if current_time > duration:
            break

        # First spike of the burst
        spike_times.append(round(current_time, 4))

        # Step 2: Remaining spikes within the burst (Intra-burst intervals)
        for i in range(spikes_per_burst - 1):
            burst_isi = random.gauss(intra_burst_isi, intra_noise_std)
            if burst_isi < refractory_period:
                burst_isi = refractory_period

            current_time = current_time + burst_isi

            if current_time <= duration:
                spike_times.append(round(current_time, 4))
            else:
                break

    return spike_times


# --- Run the simulation for all three neurons ---

# 1. Regular neuron: mean ISI of 0.1 [s] (~10 [Hz]), small noise of 0.005 [s]
regular_spikes = generate_regular_spikes(
    duration=DURATION,
    mean_isi=0.1,
    noise_std=0.005,
    refractory_period=REFRACTORY_PERIOD
)

# 2. Irregular neuron: mean firing rate of 10 [Hz] (Poisson process)
irregular_spikes = generate_irregular_spikes(
    duration=DURATION,
    firing_rate=10.0,
    refractory_period=REFRACTORY_PERIOD
)

# 3. Bursting neuron: 4 spikes per burst, 0.015 [s] intra-burst, 0.5 [s] inter-burst
bursting_spikes = generate_bursting_spikes(
    duration=DURATION,
    spikes_per_burst=4,
    intra_burst_isi=0.015,
    inter_burst_isi=0.5,
    intra_noise_std=0.002,
    inter_noise_std=0.05,
    refractory_period=REFRACTORY_PERIOD
)

# Print basic summary for verification
print(f"Regular neuron:   {len(regular_spikes)} spikes | First 5: {regular_spikes[:5]}")
print(f"Irregular neuron: {len(irregular_spikes)} spikes | First 5: {irregular_spikes[:5]}")
print(f"Bursting neuron:  {len(bursting_spikes)} spikes | First 8: {bursting_spikes[:8]}")


###Part B

import math
import matplotlib.pyplot as plt


def compute_isis(spike_times):
    """
    Computes the list of Inter-Spike Intervals (ISIs) from sorted spike times.
    """
    isis = []
    for i in range(len(spike_times) - 1):
        interval = spike_times[i + 1] - spike_times[i]
        isis.append(interval)
    return isis


def compute_mean(values):
    """
    Computes the arithmetic mean of a list of numbers.
    """
    if len(values) == 0:
        return 0.0

    total = 0.0
    for val in values:
        total = total + val
    return total / len(values)


def compute_std(values, mean_val):
    """
    Computes the standard deviation of a list of numbers.
    """
    if len(values) == 0:
        return 0.0

    squared_diff_sum = 0.0
    for val in values:
        diff = val - mean_val
        squared_diff_sum = squared_diff_sum + (diff * diff)

    variance = squared_diff_sum / len(values)
    return math.sqrt(variance)


def analyze_neuron(name, spike_times, duration):
    """
    Computes and prints numerical summary statistics for a single neuron.
    Returns the list of ISIs for plotting.
    """
    num_spikes = len(spike_times)
    mean_firing_rate = num_spikes / duration  # Firing rate [Hz]

    isis = compute_isis(spike_times)
    mean_isi = compute_mean(isis)             # Mean ISI [s]
    std_isi = compute_std(isis, mean_isi)     # ISI standard deviation [s]

    # Coefficient of Variation (CV = std / mean)
    if mean_isi > 0:
        cv = std_isi / mean_isi
    else:
        cv = 0.0

    print(f"--- {name} Neuron ---")
    print(f"Total spikes:     {num_spikes}")
    print(f"Mean firing rate: {mean_firing_rate:.2f} [Hz]")
    print(f"Mean ISI:         {mean_isi:.4f} [s]")
    print(f"ISI Std:          {std_isi:.4f} [s]")
    print(f"CV (Std/Mean):    {cv:.2f}\n")

    return isis


# --- 1. Numerical Analysis ---

regular_isis = analyze_neuron("Regular", regular_spikes, DURATION)
irregular_isis = analyze_neuron("Irregular", irregular_spikes, DURATION)
bursting_isis = analyze_neuron("Bursting", bursting_spikes, DURATION)


# --- 2. Visual Analysis: Raster Plot ---

plt.figure(figsize=(10, 4))

all_spikes = [regular_spikes, irregular_spikes, bursting_spikes]
neuron_labels = ["Regular", "Irregular", "Bursting"]
colors = ["tab:blue", "tab:orange", "tab:green"]

# Draw vertical tick marks for each neuron's spike times
plt.eventplot(all_spikes, colors=colors, linelengths=0.6)

plt.yticks([0, 1, 2], neuron_labels)
plt.xlabel("Time [s]")
plt.ylabel("Neuron Type")
plt.title("Raster Plot of Simulated Neural Firing Patterns (5 [s])")
plt.xlim(0, DURATION)
plt.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# --- 3. Visual Analysis: ISI Histograms ---

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

isi_datasets = [regular_isis, irregular_isis, bursting_isis]

for i in range(3):
    axes[i].hist(isi_datasets[i], bins=15, color=colors[i], edgecolor="black", alpha=0.7)
    axes[i].set_title(f"{neuron_labels[i]} - ISI Distribution")
    axes[i].set_xlabel("ISI [s]")
    axes[i].set_ylabel("Count")
    axes[i].grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()


### Part C

# --- Part C: Simple Verification Checks ---

# 1. Temporal Check: Are all ISIs positive and all spikes within 0 to 5 [s]?
def check_temporal(name, spike_times, duration):
    all_valid = True

    for t in spike_times:
        if t <= 0.0 or t > duration:
            all_valid = False

    isis = compute_isis(spike_times)
    for interval in isis:
        if interval <= 0.0:
            all_valid = False

    print(f"Temporal Check ({name}): {'PASS' if all_valid else 'FAIL'}")


# 2. Statistical Check: Does higher noise_std increase the ISI standard deviation?
def check_statistical(duration, refractory_period):
    random.seed(42)
    low_noise_spikes = generate_regular_spikes(duration, 0.1, 0.005, refractory_period)

    random.seed(42)
    high_noise_spikes = generate_regular_spikes(duration, 0.1, 0.03, refractory_period)

    low_isis = compute_isis(low_noise_spikes)
    high_isis = compute_isis(high_noise_spikes)

    low_std = compute_std(low_isis, compute_mean(low_isis))
    high_std = compute_std(high_isis, compute_mean(high_isis))

    passed = high_std > low_std
    print(f"Statistical Check (Noise increases Std): {'PASS' if passed else 'FAIL'}")
    print(f"   Low noise Std: {low_std:.4f} [s] | High noise Std: {high_std:.4f} [s]")


# 3. Edge Case Check: Does a duration of 0 [s] return empty spike lists?
def check_edge_case(refractory_period):
    reg_empty = generate_regular_spikes(0.0, 0.1, 0.005, refractory_period)
    irreg_empty = generate_irregular_spikes(0.0, 10.0, refractory_period)
    burst_empty = generate_bursting_spikes(0.0, 4, 0.015, 0.5, 0.002, 0.05, refractory_period)

    passed = (len(reg_empty) == 0) and (len(irreg_empty) == 0) and (len(burst_empty) == 0)
    print(f"Edge Case Check (Duration = 0 [s]): {'PASS' if passed else 'FAIL'}")


# --- Run the checks ---
check_temporal("Regular", regular_spikes, DURATION)
check_temporal("Irregular", irregular_spikes, DURATION)
check_temporal("Bursting", bursting_spikes, DURATION)
check_statistical(DURATION, REFRACTORY_PERIOD)
check_edge_case(REFRACTORY_PERIOD)

# How we would distinguish between the three neuron types based on their ISI distributions:

"""
- Problem: A 5 [s] recording contains only ~50 spikes, which is a small sample. In the Irregular neuron, random chance can create a few very short intervals in a row followed by a gap. This can briefly look like a Bursting neuron in one run, while another run looks completely different.

- Even in the Regular neuron, exact spike times do not stay aligned across runs. Small timing noise (0.005 [s]) adds up over time, causing the runs to drift out of sync by the end of the 5 [s] window. 
However, the relative spacing (ISI) and CV remain very stable, so we don't want to change anything.

- Exact spike times and total spike counts vary between runs (especially in the Irregular neuron). 
What remains stable is the overall pattern, the shape of the ISI distribution, and the general CV range (CV << 1 for Regular, CV ≈ 1 for Irregular, CV > 1 for Bursting).

- Distinguishing Neurons from Observations Alone :
1. Step 1 (Check CV): A very low CV (e.g., less than 0.3) immediately identifies the Regular neuron.
2. Step 2 (Check ISI Histogram & Raster Plot): Because a short 5 [s] Irregular recording can sometimes have CV > 1, separate Irregular from Bursting by checking the ISI histogram for two distinct peaks (bimodality) and checking the raster plot for repeated, tight clusters of short intervals separated by long silences.
"""


# In cocnlusion:

"""
Models and Assumptions
----------------------
All three neurons were simulated over 5.0 [s] by cumulatively adding positive
Inter-Spike Intervals (ISIs) with a minimum refractory period of 0.002 [s] to
guarantee chronological order:

- Regular: Gaussian ISIs (mean = 0.1 [s], std = 0.005 [s]), representing steady
  pacemaker activity with minor jitter.
- Irregular: Exponential ISIs (10.0 [Hz]), representing a memoryless Poisson
  process.
- Bursting: Alternating quiet intervals (0.5 [s], std = 0.05 [s]) and 4-spike
  clusters (0.015 [s] intra-burst ISI, std = 0.002 [s]).

Duration, burst size, refractory period, and distribution means are
deterministic, while interval variability is stochastic.

Scientific Interpretation
-------------------------
Mean firing rate alone cannot distinguish these patterns because all three can
average ~7-10 [Hz]. Instead, their temporal structure separates them: Regular
firing shows uniform spacing and a narrow ISI peak (CV << 1), Irregular firing
shows a right-skewed exponential ISI distribution (CV ~ 1), and Bursting shows
a bimodal ISI distribution separating short intra-burst and long inter-burst
intervals (CV > 1). Across repeated realizations, exact spike times and counts
vary, especially in short 5.0 [s] windows, but the ISI distribution shape and
CV remain stable enough to classify each neuron from observations alone.
"""