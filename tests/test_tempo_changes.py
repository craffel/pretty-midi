import io

import mido
import numpy as np

import pretty_midi


def _midi_with_tempos(tempos):
    """Build a type 1 MIDI file with (absolute tick, tempo) events on track 0."""
    mid = mido.MidiFile(ticks_per_beat=1024)
    track = mido.MidiTrack()
    last_tick = 0
    for tick, tempo in tempos:
        track.append(mido.MetaMessage(
            'set_tempo', tempo=tempo, time=tick - last_tick))
        last_tick = tick
    track.append(mido.MetaMessage('end_of_track', time=0))
    mid.tracks.append(track)
    notes = mido.MidiTrack()
    notes.append(mido.Message('note_on', note=60, velocity=100, time=0))
    notes.append(mido.Message('note_off', note=60, time=20000))
    mid.tracks.append(notes)
    output = io.BytesIO()
    mid.save(file=output)
    output.seek(0)
    return pretty_midi.PrettyMIDI(output)


def test_first_tempo_at_tick_zero_wins():
    # #204: several set_tempo events at tick 0. The first one is the
    # initial tempo; the later ones at the same tick must not replace it.
    pm = _midi_with_tempos([(0, 499999), (0, 983612), (0, 983684),
                            (16383, 983612), (16384, 983684)])
    times, tempi = pm.get_tempo_changes()
    np.testing.assert_allclose(
        tempi, [6e7 / 499999, 6e7 / 983612, 6e7 / 983684])
    np.testing.assert_allclose(
        times, [0., 16383 * 60. / ((6e7 / 499999) * 1024),
                16383 * 60. / ((6e7 / 499999) * 1024)
                + 60. / ((6e7 / 983612) * 1024)])


def test_single_tempo_at_tick_zero():
    pm = _midi_with_tempos([(0, 400000), (1024, 500000)])
    times, tempi = pm.get_tempo_changes()
    np.testing.assert_allclose(tempi, [150., 120.])
    np.testing.assert_allclose(times, [0., 1024 * 60. / (150. * 1024)])
