"""Normalize byte frequencies for each independent radix-243 record."""
SLOTS=4096

def frequencies(counts):
    # Largest remainders with a floor of one for every observed symbol.
    # Integer arithmetic makes the emitted file independent of the host.
    total = sum(counts)
    used = sum(c > 0 for c in counts)
    split = [divmod(n * (SLOTS - used), total) for n in counts]
    freq = [q + int(counts[i] > 0) for i, (q, _) in enumerate(split)]
    missing = SLOTS - sum(freq)
    for i in sorted(range(256), key=lambda x: -split[x][1])[:missing]:
        freq[i] += 1
    assert sum(freq) == SLOTS
    return freq
