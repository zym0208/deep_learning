"""Live mode of the piano-hands demo: an audio file -> hand motion (.hmotion) + piano notes (.json).

  generate.py <audio file> <output folder>
Prints  PROGRESS <0..1> <message>  lines for the app, then DONE (or ERROR <message>), and writes
<output folder>/song.json, audio.wav, ai.hmotion, notes.json.

The audio is cut into 8-second windows (the model's clip length, up to MAX_WINDOWS); each window
goes through the motion model, the windows are joined and turned into MANO hand meshes.
The notes come from a piano transcription model (ByteDance piano_transcription_inference).
"""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR, SEC, FPS = 16000, 8, 30
MAX_WINDOWS = 4                       # at most 32 s of music per song


def progress(p, msg):
    print(f'PROGRESS {p:.3f} {msg}', flush=True)


def main(src, out):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    progress(0.02, 'Reading audio …')
    import soundfile as sf, math
    from scipy.signal import resample_poly
    try:
        with sf.SoundFile(src) as f:
            sr=f.samplerate
            y=f.read(sr*MAX_WINDOWS*SEC, dtype='float32',always_2d=True).mean(axis=1)
        if sr!=SR:
            g=math.gcd(sr,SR)
            y=resample_poly(y,SR//g,sr//g).astype('float32')
    except sf.LibsndfileError:
        import librosa
        y,_=librosa.load(src,sr=SR,mono=True,duration=MAX_WINDOWS*SEC)
    if len(y) < SR * 2:
        raise RuntimeError('Select at least 2 seconds of audio.')
    n = int(min(MAX_WINDOWS, np.ceil(len(y) / (SR * SEC))))
    y = np.pad(y, (0, max(0, n * SR * SEC - len(y))))[: n * SR * SEC]
    sf.write(os.path.join(out, 'audio.wav'), y, SR)

    progress(0.08, 'Transcribing piano notes …')
    notes = transcribe(y)
    json.dump({'source': os.path.basename(src), 'start': 0.0, 'notes': notes},
              open(os.path.join(out, 'notes.json'), 'w', encoding='utf8'))

    import model_runner                        # the motion model (see model_runner.py)
    progress(0.2, f'Loading {model_runner.NAME}…')
    m = model_runner.load()
    parts = []
    for i in range(n):
        progress(0.25 + 0.6 * i / n, f'Generating motion {i+1}/{n}…')
        parts.append(model_runner.predict(m, y[i * SR * SEC:(i + 1) * SR * SEC]))
    motion = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    npz = os.path.join(out, 'ai.npz')
    np.savez(npz, fps=FPS, **motion)

    progress(0.88, 'Building hand meshes …')
    sys.path.insert(0, HERE)
    import s2c_to_hmotion
    s2c_to_hmotion.convert(npz, os.path.join(out, 'ai.hmotion'))
    print('Raw prediction saved', npz)

    title = os.path.splitext(os.path.basename(src))[0]
    json.dump({'title': title, 'subtitle': f'HCAA · {n*SEC} s · {time.strftime("%m-%d %H:%M")}',
               'audio': 'audio.wav', 'gt': '', 'ai': 'ai.hmotion', 'notes': 'notes.json'},
              open(os.path.join(out, 'song.json'), 'w', encoding='utf8'), ensure_ascii=False)
    progress(1.0, f'Done in {time.time() - t0:.0f} s')
    print('DONE', flush=True)


def transcribe(y16k):
    """Piano notes [{pitch, on, off, velocity}] from the audio (seconds)."""
    import librosa, torch
    from piano_transcription_inference import PianoTranscription, sample_rate
    ckpt = os.path.join('D:/PianoDemo/live', 'weights', 'note_F1=0.9677_pedal_F1=0.9186.pth')
    t = PianoTranscription(device='cuda' if torch.cuda.is_available() else 'cpu', checkpoint_path=ckpt)
    audio = y16k if sample_rate==SR else librosa.resample(y16k, orig_sr=SR, target_sr=sample_rate)
    midi = os.path.join(os.path.abspath(sys.argv[2]), 'pianodemo_notes.mid')
    res = t.transcribe(audio, midi)
    ev = res['est_note_events']
    del t; torch.cuda.empty_cache()
    return [{'pitch': int(e['midi_note']), 'on': round(float(e['onset_time']), 4),
             'off': round(float(e['offset_time']), 4), 'velocity': int(e['velocity'])} for e in ev]


if __name__ == '__main__':
    try:
        main(sys.argv[1], sys.argv[2])
    except Exception as e:
        traceback.print_exc()
        print('ERROR ' + (str(e) if isinstance(e, RuntimeError) else f'Error {type(e).__name__}: {e}'), flush=True)
        sys.exit(1)
