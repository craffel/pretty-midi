from io import BytesIO

import mido
import numpy as np
import pytest

import pretty_midi


def control(number, value, time=0):
    return mido.Message('control_change', control=number, value=value,
                        time=time)


@pytest.mark.parametrize('setup,later_changes,wheel,expected_bends', [
    ([], [], 4096, (1., 1.)),
    ([control(101, 0), control(100, 0), control(6, 12)], [], 4096, (6., 6.)),
    ([control(100, 0), control(101, 0), control(6, 12), control(38, 50)],
     [], -4096, (-6.25, -6.25)),
    ([control(101, 0), control(100, 0), control(6, 12)],
     [control(6, 4, time=480)], 4096, (6., 2.)),
    ([control(101, 0), control(100, 0), control(6, 12), control(101, 127),
      control(100, 127), control(6, 0)], [], 4096, (6., 6.)),
    ([control(101, 0), control(100, 0), control(6, 12), control(99, 1),
      control(98, 0), control(6, 0)], [], 4096, (6., 6.)),
    ([control(101, 0), control(100, 0), control(6, 12), control(38, 50),
      control(96, 0), control(97, 0), control(97, 0)], [], 4096,
     (6.245, 6.245)),
    ([control(101, 0), control(100, 0), control(6, 4)],
     [control(97, 0, time=480)], 4096, (2., 1.995)),
    ([control(101, 0), control(100, 0), control(6, 3), control(38, 99)],
     [control(96, 0, time=480), control(6, 5)], 4096, (1.995, 2.5)),
    ([control(101, 0), control(100, 0), control(6, 12), control(121, 0),
      control(6, 0)], [], 4096, (6., 6.)),
])
def test_pitch_bend_sensitivity_from_midi(
        setup, later_changes, wheel, expected_bends):
    track = mido.MidiTrack([mido.Message('program_change', program=79)])
    track.extend(setup)
    track.append(mido.Message('note_on', note=69, velocity=100))
    track.append(mido.Message('pitchwheel', pitch=wheel, time=240))
    track.extend(later_changes)
    track.append(mido.Message('note_off', note=69, time=1200))
    wire = BytesIO()
    mido.MidiFile(type=0, ticks_per_beat=480, tracks=[track]).save(file=wire)
    wire.seek(0)
    midi = pretty_midi.PrettyMIDI(wire)
    roll = midi.get_piano_roll(fs=100)
    fs = 8000
    audio = midi.synthesize(fs=fs, normalize=False)

    for frame, bend in zip((50, 90), expected_bends):
        pitch = 69 + bend
        lower = int(pitch)
        fraction = pitch - lower
        expected_roll = np.zeros(128)
        expected_roll[lower:lower + 2] = [100 * (1 - fraction), 100 * fraction]
        np.testing.assert_allclose(roll[:, frame], expected_roll, atol=1e-10)
        start = int(frame / 100 * fs)
        window = audio[start:start + fs // 5]
        resolution = 8 * len(window)
        spectrum = np.abs(np.fft.rfft(
            window * np.hanning(len(window)), n=resolution))
        observed_hz = np.argmax(spectrum) * fs / resolution
        assert observed_hz == pytest.approx(440 * 2**(bend / 12), abs=1.)

    max_frequency = 440 * 2**(max((0.,) + expected_bends) / 12)
    max_step = 2 * np.pi * max_frequency / fs * 100
    assert np.abs(np.diff(audio)).max() < 1.05 * max_step


@pytest.mark.parametrize('key,wheel', [(0, 4096), (127, -4096)])
def test_fractional_bend_at_pitch_boundary(key, wheel):
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes = [pretty_midi.Note(100, key, 0, 1)]
    instrument.control_changes = [
        pretty_midi.ControlChange(number, value, 0)
        for number, value in [(101, 0), (100, 0), (6, 1)]
    ]
    instrument.pitch_bends = [pretty_midi.PitchBend(wheel, 0)]
    expected = np.zeros(128)
    expected[key] = expected[key + int(np.sign(wheel))] = 50
    np.testing.assert_array_equal(instrument.get_piano_roll()[:, 50], expected)
