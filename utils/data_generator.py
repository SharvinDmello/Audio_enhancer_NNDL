import numpy as np
import tensorflow as tf
from data_loader import VoiceBankDataLoader
from utils.audio_processor import AudioProcessor

class SpeechDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, mode="train", batch_size=8, target_shape=(256, 256)):
        self.mode = mode
        self.batch_size = batch_size
        self.target_shape = target_shape
        self.data_loader = VoiceBankDataLoader()
        self.audio_processor = AudioProcessor()
        
        self.filenames = self.data_loader.get_all_filenames(mode)
        
    def __len__(self):
        return min(100, len(self.filenames) // self.batch_size)
    
    def __getitem__(self, idx):
        batch_clean_specs = []
        batch_noisy_specs = []
        
        for i in range(self.batch_size):
            file_idx = (idx * self.batch_size + i) % len(self.filenames)
            filename = self.filenames[file_idx]
            
            try:
                clean_audio, noisy_audio = self.data_loader.get_audio_pair(filename, self.mode)
                
                clean_spec = self.audio_processor.audio_to_spectrogram(clean_audio)
                noisy_spec = self.audio_processor.audio_to_spectrogram(noisy_audio)
                
                clean_spec = self._adjust_spectrogram_shape(clean_spec, self.target_shape)
                noisy_spec = self._adjust_spectrogram_shape(noisy_spec, self.target_shape)
                
                clean_spec = self.audio_processor.normalize_spectrogram(clean_spec)
                noisy_spec = self.audio_processor.normalize_spectrogram(noisy_spec)
                
                clean_spec = np.expand_dims(clean_spec, axis=-1)
                noisy_spec = np.expand_dims(noisy_spec, axis=-1)
                
                batch_clean_specs.append(clean_spec)
                batch_noisy_specs.append(noisy_spec)
                
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        
        return np.array(batch_noisy_specs), np.array(batch_clean_specs)
    
    def _adjust_spectrogram_shape(self, spectrogram, target_shape):
        current_shape = spectrogram.shape
        
        if current_shape[0] < target_shape[0] or current_shape[1] < target_shape[1]:
            pad_height = max(0, target_shape[0] - current_shape[0])
            pad_width = max(0, target_shape[1] - current_shape[1])
            spectrogram = np.pad(spectrogram, ((0, pad_height), (0, pad_width)), mode='constant')
        
        if current_shape[0] > target_shape[0] or current_shape[1] > target_shape[1]:
            crop_height = min(current_shape[0], target_shape[0])
            crop_width = min(current_shape[1], target_shape[1])
            spectrogram = spectrogram[:crop_height, :crop_width]
        
        return spectrogram
    
    def on_epoch_end(self):
        np.random.shuffle(self.filenames)

if __name__ == "__main__":
    generator = SpeechDataGenerator()
    print("Data generator working!")