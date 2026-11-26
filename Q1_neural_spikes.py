import random

# Set a fixed seed for reproducible results across runs
random.seed(42)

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