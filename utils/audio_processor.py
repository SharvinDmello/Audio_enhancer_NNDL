import numpy as np
import librosa

class AudioProcessor:
    def __init__(self, sr=16000, n_fft=512, hop_length=128):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = n_fft
    
    def audio_to_spectrogram(self, audio):
        stft = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)
        spectrogram = np.abs(stft)
        return spectrogram
    
    def spectrogram_to_audio(self, spectrogram, phase):
        stft = spectrogram * np.exp(1j * phase)
        audio = librosa.istft(stft, hop_length=self.hop_length, win_length=self.win_length)
        return audio
    
    def get_phase(self, audio):
        stft = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.win_length)
        phase = np.angle(stft)
        return phase
    
    def normalize_spectrogram(self, spectrogram):
        spectrogram = np.log1p(spectrogram)
        return (spectrogram - np.min(spectrogram)) / (np.max(spectrogram) - np.min(spectrogram))
    
    def denormalize_spectrogram(self, spectrogram_norm, original_min, original_max):
        spectrogram = spectrogram_norm * (original_max - original_min) + original_min
        return np.expm1(spectrogram)

if __name__ == "__main__":
    processor = AudioProcessor()
    print("AudioProcessor created successfully!")