import hashlib
from pathlib import Path
import numpy as np
from app.realtime import load_source

from app.realtime import PAYLOAD_SIZE, intToFloats, floatToInts

meat = dict(sample_rate=16000, sample_width_bytes=2, bits_per_sample=16, min_value=-32768, max_value=32767, dtype_name='int16')

PAYLOAD_SIZE = 320

class Cipher:
    @staticmethod
    def initHaos(secret,index):
        hash = hashlib.sha256(f'{secret}:{index}'.encode()).digest()
        return (int.from_bytes(hash[:8], 'big') + 0.5) / 2 ** 64
    
    def __init__(self, secret):
        self.secret = str(secret)
        self.script = load_source(Path(__file__).with_name('script1.py'))

    def encode(self, voice, index):
        data, _ = self.script['encrypt_signal'](floatToInts(voice).astype(np.int64), meat, self.initHaos(self.secret, index), 0.9876543210987654, PAYLOAD_SIZE)
        return intToFloats(data)
        
    def decode(self, wire, index):
        data, _ = self.script['decrypt_signal'](floatToInts(wire).astype(np.int64), meat , self.initHaos(self.secret, index), 0.9876543210987654, PAYLOAD_SIZE)
        return intToFloats(data)

    def close(self):
        pass