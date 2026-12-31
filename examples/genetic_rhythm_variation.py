"""Generate a drum variation and write original.mid and variation.mid.

Paper: Target-Based Rhythmic Pattern Generation and Variation with
Genetic Algorithms
Authors: Cárthach Ó Nuanáin, Perfecto Herrera, Sergi Jordà (2015).
Programmer: Omri Besan.
Selection and onset matching follow Cárthach Ó Nuanáin's SimpleGA:
https://github.com/carthach/SimpleGA

Run from the repository root with pretty_midi installed:
    python examples/genetic_rhythm_variation.py --seed 7
    python examples/genetic_rhythm_variation.py --measure directed_swap \
        --output-dir swap

One list describes one drum on a regular grid. Each 1 starts a hit and
each 0 is a rest. Four steps per quarter note gives sixteenth notes.
"""

import argparse
import heapq
import random
from pathlib import Path

import pretty_midi


def _check_rhythm(rhythm):
    if any(bit not in (0, 1) for bit in rhythm):
        raise ValueError('Rhythm values must be 0 or 1.')


def _check_pair(target, candidate):
    if len(target) != len(candidate):
        raise ValueError('Rhythms must have the same length.')
    _check_rhythm(target)
    _check_rhythm(candidate)


def hamming_distance(target, candidate):
    """Count differing grid positions.

    >>> hamming_distance([1, 0, 0], [0, 0, 1])
    2
    """
    _check_pair(target, candidate)
    return sum(a != b for a, b in zip(target, candidate))


def rhythm_fitness(target, candidate):
    """Return the fraction of matching positions.

    >>> rhythm_fitness([1, 0, 1, 0], [1, 0, 0, 0])
    0.75
    """
    if not target:
        raise ValueError('Rhythm must not be empty.')
    return 1.0 - hamming_distance(target, candidate) / len(target)


def _shortest_path(graph, goal):
    """Find the minimum displacement from the first pair using Dijkstra."""
    start = (0, 0)
    costs = {start: 0}
    queue = [(0, start)]
    while queue:
        cost, node = heapq.heappop(queue)
        if node == goal:
            return cost
        if cost > costs[node]:
            continue
        for neighbor, weight in graph[node]:
            total = cost + weight
            if neighbor not in costs or total < costs[neighbor]:
                costs[neighbor] = total
                heapq.heappush(queue, (total, neighbor))
    raise RuntimeError('No complete onset matching found.')


def directed_swap_distance(target, candidate):
    """Match hits in order, covering every hit in the shorter onset list.

    A hit in the shorter list can receive several matches. When one
    rhythm is silent, use the number of hits in the other as the cost.

    >>> directed_swap_distance([1, 0, 0, 1], [1, 0, 0, 0])
    3
    """
    _check_pair(target, candidate)
    if not target:
        raise ValueError('Rhythm must not be empty.')
    first = [i for i, hit in enumerate(target) if hit]
    second = [i for i, hit in enumerate(candidate) if hit]
    short, long = sorted((first, second), key=len)
    if not short:
        return len(long)
    if len(short) == len(long):
        return sum(abs(a - b) for a, b in zip(short, long))

    # State (i, j) pairs short[i] with long[j]. Each next long hit
    # either repeats the current match or advances by one short hit.
    # Leave enough long hits to cover every remaining short hit.
    extra = len(long) - len(short)
    graph = {}
    for i, position in enumerate(short):
        for j in range(i, i + extra + 1):
            edges = []
            if j < i + extra:
                edges.append(((i, j + 1), abs(position - long[j + 1])))
            if i + 1 < len(short):
                weight = abs(short[i + 1] - long[j + 1])
                edges.append(((i + 1, j + 1), weight))
            graph[i, j] = edges

    goal = (len(short) - 1, len(long) - 1)
    return abs(short[0] - long[0]) + _shortest_path(graph, goal)


def directed_swap_fitness(target, candidate):
    """Convert displacement to similarity, with 1 for an exact match.

    >>> directed_swap_fitness([1, 0], [0, 1])
    0.5
    """
    return 1.0 / (1 + directed_swap_distance(target, candidate))


def single_point_crossover(parent_a, parent_b, cut_index):
    """Join the first parent's prefix to the second parent's suffix."""
    _check_pair(parent_a, parent_b)
    if not 0 <= cut_index < len(parent_a):
        raise ValueError('Crossover point outside the rhythm.')
    return parent_a[:cut_index] + parent_b[cut_index:]


def mutate_rhythm(rhythm, index, new_value):
    """Replace one step in a copy. A replacement can repeat its old value."""
    _check_rhythm(rhythm)
    if not 0 <= index < len(rhythm) or new_value not in (0, 1):
        raise ValueError('Invalid mutation index or value.')
    result = rhythm[:]
    result[index] = new_value
    return result


_FITNESS = {'hamming': rhythm_fitness, 'directed_swap': directed_swap_fitness}


def generate_rhythm_variation(target, population_size=30, target_fitness=1.0,
                              mutation_rate=0.3, generations=100,
                              random_seed=None, distance_measure='hamming'):
    """Return the best binary rhythm found, possibly the target itself.

    Stop once the best score reaches target_fitness or after the given
    number of generations. The threshold is not guaranteed. mutation_rate
    is the probability of replacing one step per child. Pass an integer
    random_seed to repeat a run with the same Python version.
    """
    if not target:
        raise ValueError('Target must not be empty.')
    _check_rhythm(target)
    if distance_measure not in _FITNESS:
        raise ValueError('Choose hamming or directed_swap.')
    for count in (population_size, generations):
        if type(count) is not int or count < 1:
            raise ValueError('Use positive integer counts for the GA.')
    if not 0 <= mutation_rate <= 1 or not 0 <= target_fitness <= 1:
        raise ValueError('Mutation rate and threshold must be in [0, 1].')

    fitness = _FITNESS[distance_measure]
    rng = random.Random(random_seed)
    size = len(target)
    population = [[rng.randint(0, 1) for _ in range(size)]
                  for _ in range(population_size)]
    best_score = -1
    for generation in range(generations + 1):
        scores = [fitness(target, rhythm) for rhythm in population]
        winner = scores.index(max(scores))
        if scores[winner] > best_score:
            best_score = scores[winner]
            best = population[winner][:]
        if best_score >= target_fitness or generation == generations:
            return best

        # Cycle through the top 20% to fill a population-sized mating pool.
        order = sorted(range(population_size), key=scores.__getitem__)
        start = int(population_size - 0.2 * population_size)
        parents = [population[i] for i in order[start:]]
        pool = [parents[i % len(parents)] for i in range(population_size)]
        children = []
        for _ in range(population_size):
            a = rng.choice(pool)
            b = rng.choice(pool)
            child = single_point_crossover(a, b, rng.randrange(size))
            if rng.random() < mutation_rate:
                child = mutate_rhythm(child, rng.randrange(size),
                                      rng.randint(0, 1))
            children.append(child)
        population = children


def rhythm_to_midi(rhythm, tempo=120, subdivision=4, pitch=36):
    """Create a single drum track at tempo BPM and subdivision steps/beat."""
    _check_rhythm(rhythm)
    if not rhythm:
        raise ValueError('Rhythm must not be empty.')
    # MIDI tempo uses a positive 24-bit count of microseconds per quarter.
    if not 60_000_000 / 0xFFFFFF <= tempo <= 60_000_000:
        raise ValueError('Tempo is outside the MIDI range in BPM.')
    # MIDI reserves the high bit of the division field for timecode.
    if type(subdivision) is not int or not 1 <= subdivision <= 32767:
        raise ValueError('Use 1 to 32767 integer steps per quarter note.')
    if type(pitch) is not int or not 0 <= pitch <= 127:
        raise ValueError('Pitch must be a MIDI note number from 0 to 127.')

    # Keep steps on whole ticks and make the writer's extra end tick small.
    resolution = subdivision * max(1, 960 // subdivision)
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo, resolution=resolution)
    drum = pretty_midi.Instrument(program=0, is_drum=True)
    step = 60.0 / tempo / subdivision
    for i, hit in enumerate(rhythm):
        if hit:
            note = pretty_midi.Note(velocity=100, pitch=pitch,
                                    start=i * step, end=(i + 1) * step)
            drum.notes.append(note)
    midi.instruments.append(drum)
    # Preserve trailing rests even when there are no notes.
    end = len(rhythm) * step
    midi.text_events.append(pretty_midi.Text('Pattern end', end))
    return midi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tempo', type=float, default=110, help='BPM')
    parser.add_argument('--subdivision', type=int, default=4,
                        help='Steps per quarter note')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output-dir', type=Path, default=Path('.'),
                        help='Output directory (existing files are kept)')
    parser.add_argument('--measure', choices=sorted(_FITNESS),
                        default='hamming')
    args = parser.parse_args()

    target = [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    variant = generate_rhythm_variation(
        target, generations=5, random_seed=args.seed,
        distance_measure=args.measure)

    outputs = [(args.output_dir / 'original.mid', target),
               (args.output_dir / 'variation.mid', variant)]
    for path, _ in outputs:
        if path.exists():
            parser.error('{} exists. Change --output-dir.'.format(path))
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for path, rhythm in outputs:
            midi = rhythm_to_midi(rhythm, args.tempo, args.subdivision)
            with path.open('xb') as stream:
                midi.write(stream)
            print('{}: {}'.format(path, ''.join(map(str, rhythm))))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    score = _FITNESS[args.measure](target, variant)
    print('{} fitness: {:.3f}'.format(args.measure, score))


if __name__ == '__main__':
    main()
