import numpy as np
import soundfile
import librosa


def extract_feature(file_path: str):
    """Extract MFCC, Chroma, and Mel features averaged over time.

    Returns a 1D float32 numpy array or None if extraction fails.
    """
    try:
        with soundfile.SoundFile(file_path) as sfh:
            X = sfh.read(dtype="float32")
            sr = sfh.samplerate
        # Convert to mono if stereo
        if X.ndim > 1:
            X = np.mean(X, axis=1)
        # Skip very short clips (< 0.5s)
        if len(X) < max(1, int(0.5 * sr)):
            return None
        mfccs = np.mean(librosa.feature.mfcc(y=X, sr=sr, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=X, sr=sr).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=X, sr=sr).T, axis=0)
        return np.hstack([mfccs, chroma, mel]).astype(np.float32)
    except Exception:
        return None
