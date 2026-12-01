import hashlib
from pathlib import Path
import numpy as np
from app.realtime import load_source
from app.realtime import PAYLOAD_SIZE, intToFloats, floatToInts
import math

meat = dict(sample_rate=16000, sample_width_bytes=2, bits_per_sample=16, min_value=-32768, max_value=32767, dtype_name='int16')

class Cipher:
    @staticmethod
    def initHaos(secret,index):
        hash = hashlib.sha256(f'{secret}:{index}'.encode()).digest()
        return (int.from_bytes(hash[:8],'big') + 0.5) / 2 ** 64

    def __init__(self, secret):
        self.script = load_source(Path(__file__).with_name('script_wavelet.py'))
        hash = hashlib.sha512(str(secret).encode()).digest()
        mod = 2 ** 64 + 1
        args = [int.from_bytes(hash[i: i + 8], 'big') % 10 ** 15 + 1 for i in (0, 8 , 16)]
        self.keys = np.asarray(self.script['ChaosKeys'](16384, 32768, mod, *args).generage_keys(), np.uint8)

    def key(self,index,n):
        off = (int(index) * 640) % len(self.keys)
        return self.keys[(off + np.arange(n)) % len(self.keys)]

    def encode(self, voice, index):
        signal = floatToInts(voice).astype(np.int32)*65538
        cipher = np.trunc((signal[::2].astype(np.float64) + signal[1::2]) / math.sqrt(2)).astype('<i4')
        bytes = cipher.view(np.uint8).copy()
        bytes ^= self.key(index,len(bytes))
        return intToFloats(bytes.view('<i2'))

    def decode(self,wire,index):
        bytes = floatToInts(wire).view(np.uint8).copy()
        bytes ^= self.key(index, len(bytes))
        cipher = bytes.view('<i4').astype(np.float64)
        return np.clip(np.repeat(cipher/math.sqrt(2), 2)/2147483647., -1, 1).astype(np.float32)

    def close(self):
        pass
