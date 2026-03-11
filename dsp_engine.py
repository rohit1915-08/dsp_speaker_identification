import numpy as np
from scipy.fftpack import dct

class SentinelDSPEngine:
    def __init__(self, sr=16000):
        # We set the sampling rate to 16kHz (Standard for voice).
        self.sr = sr
        
        # 400 samples = 25ms. In DSP, we assume speech is 'stable' only in short bursts.
        self.frame_len = 400
        
        # 160 samples = 10ms. We slide the window forward by 10ms to catch everything.
        self.frame_step = 160
        
        # Hamming window prevents 'glitches' at the edges of our 25ms chunks.
        self.window = np.hamming(self.frame_len)
        
        # Pre-compute the Mel Filterbank (This mimics how human ears hear).
        self.fbank = self._get_mel_filterbanks(26, 512)

    def _get_mel_filterbanks(self, nfilt, nfft):
        """
        WORKFLOW: Converting linear frequency (Hz) to human-like perception (Mel).
        """
        low_mel = 0
        # Formula to find the max Mel frequency based on our Nyquist frequency (sr/2).
        high_mel = 2595 * np.log10(1 + (self.sr / 2) / 700)
        
        # Create 'nfilt' number of points spaced out on the Mel scale.
        mel_points = np.linspace(low_mel, high_mel, nfilt + 2)
        
        # Convert those Mel points back to Hz so we can map them to our FFT bins.
        hz_points = 700 * (10**(mel_points / 2595) - 1)
        bin = np.floor((nfft + 1) * hz_points / self.sr).astype(int)
        
        # Create triangular filters. This basically 'groups' frequencies together.
        fbank = np.zeros((nfilt, int(nfft / 2 + 1)))
        for m in range(1, nfilt + 1):
            # Left side of the triangle
            for k in range(bin[m-1], bin[m]):
                fbank[m-1, k] = (k - bin[m-1]) / (bin[m] - bin[m-1])
            # Right side of the triangle
            for k in range(bin[m], bin[m+1]):
                fbank[m-1, k] = (bin[m+1] - k) / (bin[m+1] - bin[m])
        return fbank

    def extract_features(self, audio_data):
        """
        WORKFLOW: The Core Signal Chain (Raw Audio -> Voice Print).
        """
        # STEP 1: PRE-EMPHASIS (High-Pass Filter)
        # We boost high frequencies (like 's' and 't' sounds) because voice is naturally bass-heavy.
        # Formula: y[n] = x[n] - 0.97 * x[n-1]
        signal = np.append(audio_data[0], audio_data[1:] - 0.97 * audio_data[:-1])
        
        mfccs = []
        # STEP 2: FRAMING & WINDOWING
        # We loop through the signal in 25ms jumps.
        for i in range(0, len(signal) - self.frame_len, self.frame_step):
            # Multiply by Hamming window to smooth out the edges of the frame.
            frame = signal[i:i + self.frame_len] * self.window
            
            # STEP 3: FFT (Fast Fourier Transform)
            # Switch from Time Domain (wave) to Frequency Domain (spectrum).
            mag_spec = np.absolute(np.fft.rfft(frame, 512))
            
            # STEP 4: POWER SPECTRUM
            # Square it to see where the energy is concentrated.
            pow_spec = (1.0 / 512) * (mag_spec ** 2)
            
            # STEP 5: MEL FILTERING & LOGARITHM
            # Group frequencies into Mel bins and take the Log (mimics human loudness perception).
            energies = np.dot(pow_spec, self.fbank.T)
            energies = np.where(energies == 0, np.finfo(float).eps, energies)
            log_energies = 10 * np.log10(energies)
            
            # STEP 6: DCT (Discrete Cosine Transform)
            # Compress the data into 13 coefficients. These represent your Vocal Tract shape.
            mfcc = dct(log_energies, type=2, axis=-1, norm='ortho')[:13]
            mfccs.append(mfcc)
            
        # We average all frames to get one solid 'ID' for the speaker.
        return np.mean(mfccs, axis=0) 

    def compute_similarity(self, v1, v2):
        """
        WORKFLOW: The Pattern Matcher.
        """
        # STEP 7: COSINE SIMILARITY
        # We treat the 13 MFCCs as a vector. We check the angle between the Enrolled voice 
        # and the Live voice. 1.0 means a perfect match!
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))