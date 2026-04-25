import os
import librosa
import numpy as np

class VoiceBankDataLoader:
    def __init__(self, data_path="dataset", sr=16000):
        self.data_path = data_path
        self.sr = sr
        
        self.clean_train_path = os.path.join(data_path, "clean_trainset_28spk_wav")
        self.noisy_train_path = os.path.join(data_path, "noisy_trainset_28spk_wav")
        self.clean_test_path = os.path.join(data_path, "clean_testset_wav")
        self.noisy_test_path = os.path.join(data_path, "noisy_testset_wav")
    
    def get_audio_pair(self, filename, mode="train"):
        if mode == "train":
            clean_path = os.path.join(self.clean_train_path, filename)
            noisy_path = os.path.join(self.noisy_train_path, filename)
        else:
            clean_path = os.path.join(self.clean_test_path, filename)
            noisy_path = os.path.join(self.noisy_test_path, filename)
        
        clean_audio, _ = librosa.load(clean_path, sr=self.sr)
        noisy_audio, _ = librosa.load(noisy_path, sr=self.sr)
        
        return clean_audio, noisy_audio
    
    def get_all_filenames(self, mode="train"):
        if mode == "train":
            path = self.clean_train_path
        else:
            path = self.clean_test_path
        
        return [f for f in os.listdir(path) if f.endswith('.wav')]

if __name__ == "__main__":
    loader = VoiceBankDataLoader()
    print("Data loader working!")