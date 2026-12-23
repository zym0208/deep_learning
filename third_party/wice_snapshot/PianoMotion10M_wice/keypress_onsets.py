import sys, json, numpy as np, librosa
root = '/scratch/leuven/395/vsc39592/pianomotion_8020'
up, video, seq = sys.argv[1], sys.argv[2], sys.argv[3]
ann = json.load(open(f'{root}/annotation/{up}/{video}/{seq}.json'))
fps, n = ann['fps'], len(ann['right'])
y, sr = librosa.load(f'{root}/audio/{up}/{video}/{seq}.mp3', sr=16000)
t = librosa.onset.onset_detect(y=y, sr=sr, units='time')
frames = np.unique(np.clip(np.round(t * fps).astype(int), 0, n - 1))
right = np.array(ann['right'])
print('fps:', fps, '| frames:', n, '| audio sec:', round(len(y) / sr, 1))
print('onsets found:', len(frames))
print('first onset frames:', frames[:10])
print('right-hand position (x,y,z) at first 3 onsets:')
print(right[frames[:3], 1:4])
