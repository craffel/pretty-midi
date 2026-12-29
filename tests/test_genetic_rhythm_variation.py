"""Tests for Target-Based Rhythmic Pattern Generation and Variation with
Genetic Algorithms by Cárthach Ó Nuanáin, Perfecto Herrera, Sergi Jordà
(2015). Programmer: Omri Besan.
"""

import importlib.util
import sys
from io import BytesIO
from pathlib import Path

import mido
import pretty_midi
import pytest


# Examples are standalone scripts outside the installed package.
path = Path(__file__).resolve().parents[1] / 'examples'
spec = importlib.util.spec_from_file_location(
    'genetic_rhythm_variation', path / 'genetic_rhythm_variation.py')
ga = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ga)


def test_distances_and_fitness():
    target = [1, 0, 0, 1]
    shifted = [0, 1, 0, 1]
    assert ga.hamming_distance(target, shifted) == 2
    assert ga.rhythm_fitness(target, shifted) == 0.5
    assert ga.directed_swap_distance(target, shifted) == 1
    assert ga.directed_swap_fitness(target, shifted) == 0.5
    silent = [0] * 4
    assert ga.directed_swap_distance(silent, silent) == 0
    assert ga.directed_swap_distance(target, silent) == 2


def test_unequal_onsets():
    # All three hits are closer to 0, but one must cover position 10.
    dense = [1, 0, 1, 1] + [0] * 7
    sparse = [1] + [0] * 9 + [1]
    assert ga.directed_swap_distance(dense, sparse) == 9
    assert ga.directed_swap_distance(sparse, dense) == 9


def test_genetic_operators():
    a, b = [1, 1, 1], [0, 0, 0]
    assert ga.single_point_crossover(a, b, 0) == b
    assert ga.single_point_crossover(a, b, 2) == [1, 1, 0]
    assert ga.mutate_rhythm(a, 1, 0) == [1, 0, 1]
    unchanged = ga.mutate_rhythm(a, 1, 1)
    assert unchanged == a and unchanged is not a
    assert a == [1, 1, 1]


@pytest.mark.parametrize('threshold, expected_calls', [(0.5, 1), (1.0, 2)])
def test_best_and_early_stop(monkeypatch, threshold, expected_calls):
    # Start at 00, improve to 10, then regress to 00 unless stopped.
    monkeypatch.setattr(ga.random.Random, 'randint', lambda self, a, b: 0)
    children = [[1, 0], [0, 0]]

    def mutate(child, index, value):
        return children.pop(0)

    monkeypatch.setattr(ga, 'mutate_rhythm', mutate)
    best = ga.generate_rhythm_variation(
        [1, 1], population_size=1, mutation_rate=1, generations=2,
        target_fitness=threshold)
    assert best == [1, 0]
    assert 2 - len(children) == expected_calls


@pytest.mark.parametrize('measure', ['hamming', 'directed_swap'])
def test_seeded_variation(measure):
    target = [1, 0, 0, 1, 0, 1, 0, 0]
    original = target[:]
    options = dict(population_size=7, generations=4, random_seed=8,
                   distance_measure=measure)
    result = ga.generate_rhythm_variation(target, **options)
    assert result == ga.generate_rhythm_variation(target, **options)
    assert len(result) == len(original)
    assert set(result) <= {0, 1}
    assert target == original


@pytest.mark.parametrize('options', [
    {'population_size': 0}, {'generations': -1}, {'mutation_rate': 1.1},
    {'target_fitness': -0.1}, {'distance_measure': 'other'},
])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        ga.generate_rhythm_variation([1, 0], **options)


def test_invalid_rhythms():
    for distance in (ga.hamming_distance, ga.directed_swap_distance):
        with pytest.raises(ValueError):
            distance([1], [0, 1])
        with pytest.raises(ValueError):
            distance([1], [2])
    with pytest.raises(ValueError):
        ga.generate_rhythm_variation([])


def test_midi_round_trip(tmp_path):
    midi = ga.rhythm_to_midi([0, 1, 0, 1], tempo=100, subdivision=2, pitch=38)
    path = str(tmp_path / 'rhythm.mid')
    midi.write(path)
    loaded = pretty_midi.PrettyMIDI(path)
    drum, = loaded.instruments
    assert drum.is_drum
    assert [n.pitch for n in drum.notes] == [38, 38]
    assert [n.start for n in drum.notes] == pytest.approx([0.3, 0.9])
    assert [n.end for n in drum.notes] == pytest.approx([0.6, 1.2])


@pytest.mark.parametrize('options', [
    {'tempo': 3}, {'tempo': float('nan')}, {'tempo': 60000001},
    {'subdivision': 0}, {'subdivision': 32768}, {'pitch': 128},
])
def test_invalid_midi(options):
    with pytest.raises(ValueError):
        ga.rhythm_to_midi([1], **options)


@pytest.mark.parametrize('tempo', [110, 120])
@pytest.mark.parametrize('subdivision', [2, 3, 4, 8, 1000])
def test_adjacent_hits(tmp_path, tempo, subdivision):
    path = str(tmp_path / 'hits.mid')
    ga.rhythm_to_midi([1, 1, 0, 1], tempo, subdivision).write(path)
    notes = pretty_midi.PrettyMIDI(path).instruments[0].notes
    step = 60.0 / tempo / subdivision
    # MIDI stores only whole microseconds per quarter note.
    assert [n.start for n in notes] == pytest.approx(
        [0, step, 3 * step], abs=3e-6 / subdivision)
    assert all(n.end > n.start for n in notes)


@pytest.mark.parametrize('rhythm', [
    [1] + [0] * 15, [0] * 16, [1] * 16, [0] * 15 + [1],
])
@pytest.mark.parametrize('tempo', [110, 120])
@pytest.mark.parametrize('subdivision', [2, 3, 4, 8, 1000, 32767])
def test_pattern_duration(rhythm, tempo, subdivision):
    stream = BytesIO()
    ga.rhythm_to_midi(rhythm, tempo, subdivision).write(stream)
    stream.seek(0)
    midi = mido.MidiFile(file=stream)
    resolution = midi.ticks_per_beat
    assert 480 <= resolution <= 32767 and resolution % subdivision == 0
    step = resolution // subdivision
    boundary = len(rhythm) * step
    tick = 0
    onsets = []
    markers = []
    for event in mido.merge_tracks(midi.tracks):
        tick += event.time
        if event.type == 'note_on' and event.velocity:
            onsets.append(tick)
        if event.type == 'text' and event.text == 'Pattern end':
            markers.append(tick)
    assert onsets == [i * step for i, hit in enumerate(rhythm) if hit]
    assert markers == [boundary]
    assert tick == boundary + 1
    # Allow one end tick and one microsecond per beat for tempo truncation.
    beats = len(rhythm) / subdivision
    tolerance = 60 / tempo / resolution + beats * 1e-6
    assert midi.length == pytest.approx(beats * 60 / tempo, abs=tolerance)


def test_silent_midi(tmp_path):
    path = str(tmp_path / 'silent.mid')
    ga.rhythm_to_midi([0, 0]).write(path)
    assert not any(i.notes for i in pretty_midi.PrettyMIDI(path).instruments)


def test_no_overwrite(tmp_path, monkeypatch):
    existing = tmp_path / 'variation.mid'
    existing.write_bytes(b'keep')
    monkeypatch.setattr(sys, 'argv', ['demo', '--output-dir', str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        ga.main()
    assert error.value.code == 2
    assert existing.read_bytes() == b'keep'
    assert not (tmp_path / 'original.mid').exists()
