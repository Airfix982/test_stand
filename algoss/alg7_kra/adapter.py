from pathlib import Path
import numpy as np
from contextlib import contextmanager
import importlib.util
import importlib
from scipy.fftpack import dct, idct
import threading
import sys
from scipy.signal import resample_poly
import os
from algoss.alg7_kra.chaos_key_cursor import ChaosKeyCursor


COMP = np.array([.800000011920929,.5,.4000000059604645,.28571000695228577,.22222000360488892,.18182000517845154,.14285999536514282,.11111000180244446,.2])
BANDS = np.array([0,2,4,7,11,16,22,30,40], dtype=int)

LEGACY_ANALYZER_LOCK = threading.RLock()

@contextmanager
def analyzerWorkdir(directory):
    with LEGACY_ANALYZER_LOCK:
        prev = Path.cwd()
        (directory / 'temp').mkdir(parents=True, exist_ok=True)
        os.chdir(str(directory))
        try:
            yield
        finally:
            os.chdir(str(prev))


def loadModuleTree(directory):
    directory = Path(directory).expanduser().resolve()
    package_name = '_nears_user_speech_algo'
    needed = ('speech_analyzer.py','pseudo_speech.py','encryption.py','single_pitch.py','DirectLPCSynthesizer.py',
              'speech_model.npz','spherical_code.npz','pseudospeech_model.npz','speech_encoder')
    missing = [name for name in needed if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError('No in --algo-dir %s: %s' % (directory, ', '.join(missing)))
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    if package_name in sys.modules:
        loaded = Path(sys.modules[package_name].__path__[0]).resolve()
    else:
        spec = importlib.util.spec_from_file_location(package_name, directory / '__init__.py', submodule_search_locations=[str(directory)]) if (directory / '__init__.py').exists() else None
        if spec:
            module = importlib.util.module_from_spec(spec)
            sys.modules[package_name] = module
            spec.loader.exec_module(module)
        else:
            import types
            module = types.ModuleType(package_name)
            module.__path__ = [str(directory)]
            sys.modules[package_name] = module
    loaded = {}
    for mod in ('speech_analyzer','pseudo_speech','encryption','single_pitch','DirectLPCSynthesizer'):
        loaded[mod] = importlib.import_module('.' + mod, package_name)
    return directory, loaded


def sphereCart(phi):
    phi = np.asarray(phi, dtype=np.float64).reshape(8)
    out = np.empty(9, dtype=np.float64)
    prod = 1.0
    for i in range(7):
        out[i] = prod * np.cos(phi[i])
        prod *= np.sin(phi[i])
    out[7], out[8] = prod*np.cos(phi[7]), prod*np.sin(phi[7])
    return out


def lpcCep(cep):
    c = np.asarray(cep, dtype=np.float64).copy()
    c[0] += 4.0
    e = np.power(10.0, idct(c, type=2, norm='ortho'))*COMP
    spectrum = np.zeros(161, dtype=np.float64)
    for b in range(8):
        start, end = int(BANDS[b]*4), int(BANDS[b+1]*4)
        spectrum[start:end] = e[b] + (e[b+1] - e[b])*np.arange(end-start)/(end-start)
    ac = (np.fft.irfft(spectrum, n=320)*320)[:13]
    ac[0] += ac[0]*1e-4 + 0.6842105263157895
    for i in range(1,13):
        ac[i] *= 1 - 6e-5*i*i
    lpc = np.zeros(12, dtype=np.float64)
    err = float(ac[0])
    if err == 0.0:
        return lpc, err
    for i in range(12):
        rr = ac[i+1] + sum(lpc[j]*ac[i-j] for j in range(i))
        r = -rr/err
        lpc[i] = r
        for j in range((i+1)//2):
            a,b = lpc[j],lpc[i-1-j]
            lpc[j],lpc[i-1-j] = a + r*b, b + r*a
        err *= 1-r*r
        if err < .001*ac[0]:
            break
    return lpc, err


class Cipher():
    encode_batch_size = 4

    def __init__(self, secret=4444):
        self.directory, script = loadModuleTree(Path(__file__).resolve().parent)
        self.secret = int(secret)
        self.analyzer = script['speech_analyzer'].Speech_Analyzer_class(self.directory/'speech_model.npz', self.directory/'spherical_code.npz')
        self.crypt = script['encryption'].Encryption_class(self.directory/'spherical_code.npz')
        self.ps = script['pseudo_speech'].Pseudospeech_Synthetizer_class(self.directory/'pseudospeech_model.npz', self.directory/'spherical_code.npz')
        self.PseudoState = script['pseudo_speech'].parameters_pseudospeech
        for attr in ('c_0', 'u_0'):
            setattr(self.ps, attr, np.asarray(getattr(self.ps, attr), dtype=np.float64).reshape(-1).copy())
        self.pitch_estimator_class = script['single_pitch'].single_pitch
        self.synth = script['DirectLPCSynthesizer'].DirectLPCSynthesizer(fs=8000, frame_size=160, periodic_mix=.5, seed=12345)
        self.enc_state = self.PseudoState(self.ps.band_num,self.ps.harm_num_max)
        self.dec_state = self.PseudoState(self.ps.band_num,self.ps.harm_num_max)
        bounds = np.array([self.ps.pitch_min,self.ps.pitch_max],dtype=np.float64)/self.ps.Fs
        self.f0 = self.pitch_estimator_class(self.ps.flng,self.ps.harm_num_max,bounds)
        self.rot = np.exp(-1j*2*np.pi*np.arange(self.ps.band_num)/self.ps.band_num)
        self.bitsPerFrame = int(self.crypt.encryption_bits[2])
        # self._key_cursor = OriginalNumpyRngCursor(self.original_seed, self.bits_per_frame)
        self.keyCursor = ChaosKeyCursor(secret=self.secret, warmup=4444, k=66.0, beta=1.44, bitsPerFrame=self.bitsPerFrame, cacheFrames=256)
        if int(self.ps.Fs)!=16000 or int(self.ps.flng)!=240 or int(self.ps.glng)!=80 or int(self.ps.flng+self.ps.glng)!=320 or int(self.analyzer.speech_frame_size)!=160:
            raise ValueError('ALG7 needs analyzer 8k/160 and pseudo speech Fs=16000, flng=240, glng=80; got speech_frame=%s, Fs=%s, flng=%s, glng=%s' % (self.analyzer.speech_frame_size, self.ps.Fs, self.ps.flng, self.ps.glng))
        self.lost_count = 0

    def getKeyForFrame(self, frame_index):
        return self.keyCursor.getKeyForFrame(frame_index)

    def keyed(self, p,e,t,idx,decrypt):
        bits = self.getKeyForFrame(idx)
        b0,b1,b2 = map(int,self.crypt.encryption_bits)
        if decrypt:
            return (self.crypt.Decrypt_translation(p,bits[:b0]),
                    self.crypt.Decrypt_translation(e,bits[b0:b1]),
                    self.crypt.Decrypt_rotation(t,bits[b1:b2]))
        return (self.crypt.Encrypt_translation(p,bits[:b0]),
                self.crypt.Encrypt_translation(e,bits[b0:b1]),
                self.crypt.Encrypt_rotation(t,bits[b1:b2]))

    def encode_batch(self, frames, indices):
        frames = np.asarray(frames, dtype=np.float32)
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) and not np.array_equal(indices, np.arange(indices[0], indices[0]+len(indices))):
            raise ValueError('ALG7 TX batch frame indices must be consecutive')
        if len(frames) != self.encode_batch_size:
            raise ValueError('Legacy LPCNet TX requires batches of exactly four 20ms frames')
        x16 = np.clip(np.rint(frames.reshape(-1)*32767.0),-32768,32767).astype(np.int16)
        x8 = resample_poly(x16.astype(np.float64), 1, 2)
        x8 = np.clip(np.rint(x8),-32768,32767).astype(np.int16)
        with analyzerWorkdir(self.directory):
            p,e,t,*_ = self.analyzer.analyze_speech(x8)
        if len(p)!=len(frames):
            raise RuntimeError('speech_encoder produced %d feature frames for %d input frames' % (len(p),len(frames)))
        out=[]
        for i,abs_index in enumerate(indices):
            pe,ee,te = self.keyed(p[i],e[i],t[:,i],abs_index,False)
            y = self.ps.synthetize_frame(pe,ee,te,self.enc_state)
            if len(y)!=320:
                raise RuntimeError('PseudoSpeech generated %d samples, expected 320' % len(y))
            out.append(np.asarray(y,dtype=np.float32)/32768.0)
        return np.asarray(out,dtype=np.float32)

    def decode_lost(self, index):
        self.lost_count += 1
        self.getKeyForFrame(index)
        return np.zeros(320, dtype=np.float32)

    def decode_frame(self, pcm, index):
        if pcm is None:
            return self.decode_lost(index)
        pcm = np.asarray(pcm, dtype=np.float32)
        x = np.asarray(np.clip(np.rint(pcm*32768.0),-32768,32767),dtype=np.int16)
        chunk = x[self.ps.glng:].astype(np.float64)
        X = np.fft.fft(chunk)
        self.dec_state.envelope_vector = 2*np.real((X[:len(X)//2]@self.ps.filter_bank.T)*self.rot)
        self.dec_state.energy_value = max(float(np.dot(chunk,chunk)),1e-12)
        self.dec_state.timbre_value = self.dec_state.envelope_vector / max(float(np.linalg.norm(self.dec_state.envelope_vector)),.001)
        self.dec_state.pitch_value = (self.ps.Fs/(2*np.pi))*self.f0.est(chunk,eps=2e-2)
        self.ps.value_to_index(self.dec_state)
        p, e, t = self.keyed(self.dec_state.pitch_index,self.dec_state.energy_index,self.dec_state.timbre_index,index,True)
        lo,span = float(self.analyzer.guard_low),float(self.analyzer.indices_range)
        pitch = float(self.analyzer.pitch_period_min) + ((float(p)-lo)/span)*(float(self.analyzer.pitch_period_max)-float(self.analyzer.pitch_period_min))
        energy = 10.0**(float(self.analyzer.energy_min) + ((float(e)-lo)/span)*(float(self.analyzer.energy_max)-float(self.analyzer.energy_min)))
        angle = np.asarray(t,dtype=np.float64).reshape(8)*np.sqrt(8.0)/2.0
        direction = sphereCart(angle)
        bands = np.maximum(energy*direction*direction,1e-12)
        cep = dct(np.log10(bands),type=2,norm='ortho')
        cep[0] -= 4.0
        lpc,g = lpcCep(cep)
        y8 = self.synth.synthesize_frame(pitch, np.log10(max(float(g), 1e-30)), lpc, timbre=None)
        y16 = resample_poly(np.asarray(y8,dtype=np.float64),2,1)
        if len(y16)!=320:
            raise RuntimeError('LPC synthesized %d samples, expected 320' % len(y16))
        out = np.nan_to_num(y16 / 32768.0, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def close(self):
        pass