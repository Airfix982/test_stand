import hashlib
from pathlib import Path
import numpy as np
from app.realtime import load_source
from app.realtime import PAYLOAD_SIZE, intToFloats, floatToInts
meat = dict(sample_rate=16000, sample_width_bytes=2, bits_per_sample=16, min_value=-32768, max_value=32767, dtype_name='int16')


class Cipher:
    @staticmethod
    def initHaos(secret,index):
        hash = hashlib.sha256(f'{secret}:{index}'.encode()).digest()
        return (int.from_bytes(hash[:8],'big') + 0.5) / 2 ** 64
    
    def __init__(self,secret):
        self.secret=str(secret)
        self.script=load_source(Path(__file__).with_name('script_lossless.py'))

    def chaos(self,index):
        a, b, c = self.script['derive_session_params_from_secret'](self.secret + ':' + str(int(index)))
        return self.script['ChebyshevSession'](a, b, c).generate(PAYLOAD_SIZE)

    def encode(self,voice,index):
        y = self.script['encrypt_chunk'](intToFloats(floatToInts(voice)).astype(np.float64), self.chaos(index))
        return (np.asarray(y) * 2 - 1).astype(np.float32)

    def decode(self, wire, index):
        y = np.clip((intToFloats(floatToInts(wire)).astype(np.float64) + 1) / 2, 0, np.nextafter(1.0, 0.0))
        return np.asarray(self.script['decrypt_chunk'](y, self.chaos(index)), np.float32)

    def close(self):pass
