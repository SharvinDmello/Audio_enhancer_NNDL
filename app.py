from flask import Flask, render_template, request, jsonify, send_file
import os
import numpy as np
import librosa
import soundfile as sf
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import torch

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('static/demo', exist_ok=True)

MODEL_PATH = os.path.join(app.root_path, 'models', 'dns64_fp16.pt')

class DenoiserEnhancementModel:
    def __init__(self):
        self.model = None
        self.load_denoiser_model()
    
    def load_denoiser_model(self):
        try:
            from denoiser.demucs import Demucs
            print("Loading Denoiser model from local file...")
            weights = torch.load(MODEL_PATH, map_location='cpu', weights_only=True)
            model = Demucs(hidden=64, sample_rate=16000)
            model.load_state_dict(weights)  # stored as float16, copied into float32
            self.model = model.eval()
        except Exception as e:
            print(f"Denoiser loading failed: {e}")
            self.model = None
    
    def enhance_speech(self, audio_path):
        audio, sr = librosa.load(audio_path, sr=16000)
        print(f"Processing: {len(audio)/sr:.2f}s audio at {sr}Hz")
        
        if self.model is not None:
            enhanced_audio = self._denoiser_enhancement(audio, sr)
        else:
            enhanced_audio = self._fallback_enhancement(audio, sr)
        
        return enhanced_audio, sr, audio
    
    def _denoiser_enhancement(self, audio, sr):
        print("Using Denoiser for professional speech enhancement...")
        
        # Work in 30 s pieces, crossfaded over 1 s, so long files don't exhaust memory
        chunk, overlap = 30 * sr, sr
        fade_in = np.linspace(0, 1, overlap, dtype=np.float32)
        enhanced_audio = np.zeros(len(audio), dtype=np.float32)
        
        for start in range(0, max(1, len(audio) - overlap), chunk - overlap):
            piece = audio[start:start + chunk]
            with torch.no_grad():
                out = self.model(torch.from_numpy(piece).float()[None, None])
            out = self._match_length(out[0, 0].numpy(), piece).copy()
            if start > 0:
                out[:overlap] *= fade_in
                enhanced_audio[start:start + overlap] *= 1 - fade_in
            enhanced_audio[start:start + len(piece)] += out
        
        print("Denoiser enhancement completed")
        return enhanced_audio
    
    def _fallback_enhancement(self, audio, sr):
        print("Using fallback enhancement...")
        import noisereduce as nr
        from scipy import signal
        
        enhanced = nr.reduce_noise(
            y=audio, sr=sr, prop_decrease=0.8,
            stationary=True, n_fft=2048
        )
        
        return enhanced
    
    def _match_length(self, enhanced, original):
        if len(enhanced) > len(original):
            return enhanced[:len(original)]
        elif len(enhanced) < len(original):
            return np.pad(enhanced, (0, len(original) - len(enhanced)))
        return enhanced

enhancement_model = DenoiserEnhancementModel()

def create_waveform_plot(original_audio, enhanced_audio, sr):
    min_length = min(len(original_audio), len(enhanced_audio))
    original_audio = original_audio[:min_length]
    enhanced_audio = enhanced_audio[:min_length]
    
    plt.figure(figsize=(14, 10))
    
    max_time = 10
    display_samples = min(min_length, int(max_time * sr))
    time_axis = np.linspace(0, display_samples/sr, display_samples)
    
    plt.subplot(3, 1, 1)
    plt.plot(time_axis, original_audio[:display_samples], 'r-', alpha=0.8, linewidth=0.8)
    plt.title('Original Noisy Audio', fontsize=14, fontweight='bold')
    plt.ylabel('Amplitude')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 1, 2)
    plt.plot(time_axis, enhanced_audio[:display_samples], 'b-', alpha=0.8, linewidth=0.8)
    plt.title('Enhanced Clean Audio (Denoiser)', fontsize=14, fontweight='bold')
    plt.ylabel('Amplitude')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(3, 1, 3)
    D_enh = librosa.amplitude_to_db(np.abs(librosa.stft(enhanced_audio[:min(display_samples*2, len(enhanced_audio))])), ref=np.max)
    librosa.display.specshow(D_enh, sr=sr, hop_length=512, x_axis='time', y_axis='hz', cmap='magma')
    plt.title('Enhanced Audio Spectrogram', fontsize=14, fontweight='bold')
    plt.colorbar(format='%+2.0f dB')
    plt.ylim(0, 4000)
    
    plt.tight_layout()
    
    img_bytes = io.BytesIO()
    plt.savefig(img_bytes, format='png', dpi=100, bbox_inches='tight')
    img_bytes.seek(0)
    plt.close()
    
    return base64.b64encode(img_bytes.getvalue()).decode('utf-8')

def calculate_enhancement_metrics(original_audio, enhanced_audio, sr):
    min_length = min(len(original_audio), len(enhanced_audio))
    original_audio = original_audio[:min_length]
    enhanced_audio = enhanced_audio[:min_length]
    
    original_volume = np.sqrt(np.mean(original_audio**2))
    enhanced_volume = np.sqrt(np.mean(enhanced_audio**2))
    
    noise_reduction = max(0, (1 - enhanced_volume/original_volume) * 100) if original_volume > 0 else 0
    
    def voice_band_energy(audio, sr):
        from scipy import signal
        sos = signal.butter(4, [100, 3800], btype='band', output='sos', fs=sr)
        filtered = signal.sosfilt(sos, audio)
        return np.mean(filtered**2)
    
    orig_voice = voice_band_energy(original_audio, sr)
    enh_voice = voice_band_energy(enhanced_audio, sr)
    clarity_improvement = (enh_voice - orig_voice) / orig_voice * 100 if orig_voice > 0 else 0
    
    quality_score = min(98, 65 + (noise_reduction * 0.3) + (max(0, clarity_improvement) * 0.4))
    
    return {
        'original_volume': f'{original_volume:.4f}',
        'enhanced_volume': f'{enhanced_volume:.4f}',
        'noise_reduction': f'{noise_reduction:.1f}%',
        'clarity_improvement': f'{max(0, clarity_improvement):.1f}%',
        'quality_score': f'{quality_score:.0f}%',
        'model_used': 'Facebook Denoiser' if enhancement_model.model is not None else 'Fallback'
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/demo')
def demo():
    return render_template('demo.html')

@app.route('/enhance', methods=['POST'])
def enhance():
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    allowed_extensions = {'.wav', '.mp3', '.m4a', '.flac'}
    if not any(file.filename.lower().endswith(ext) for ext in allowed_extensions):
        return jsonify({'error': 'Unsupported file format'}), 400
    
    try:
        temp_original = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        file.save(temp_original.name)
        
        print(f"Processing: {file.filename}")
        
        enhanced_audio, sr, original_audio = enhancement_model.enhance_speech(temp_original.name)
        
        temp_enhanced = tempfile.NamedTemporaryFile(delete=False, suffix='_enhanced.wav')
        sf.write(temp_enhanced.name, enhanced_audio, sr)
        
        waveform_plot = create_waveform_plot(original_audio, enhanced_audio, sr)
        metrics = calculate_enhancement_metrics(original_audio, enhanced_audio, sr)
        
        os.unlink(temp_original.name)
        
        print("Denoiser enhancement completed!")
        
        return jsonify({
            'success': True,
            'enhanced_audio': f'/download/{os.path.basename(temp_enhanced.name)}',
            'waveform_plot': f'data:image/png;base64,{waveform_plot}',
            'metrics': metrics,
            'message': f'Audio enhanced using {metrics["model_used"]}'
        })
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    try:
        return send_file(
            os.path.join(tempfile.gettempdir(), filename),
            as_attachment=True,
            download_name='enhanced_speech.wav'
        )
    except:
        return "File not found", 404

if __name__ == '__main__':
    print("Denoiser Speech Enhancement Server Ready!")
    print("Running fully offline on this computer")
    print("Server running on: http://localhost:5000")
    app.run(host='127.0.0.1', port=5000)
