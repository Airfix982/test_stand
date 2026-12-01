import hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
from app.realtime import PAYLOAD_SIZE, intToFloats, floatToInts, load_source

meat = dict(sample_rate=16000, sample_width_bytes=2, bits_per_sample=16, min_value=-32768, max_value=32767, dtype_name='int16')

class Cipher:
    @staticmethod
    def initHaos(secret, index):
        hash = hashlib.sha256(f'{secret}:{index}'.encode()).digest()
        return (int.from_bytes(hash[:8], 'big') + 0.5) / 2 ** 64

    def __init__(self, secret):
        self.secret = str(secret)
        self.script = load_source(Path(__file__).with_name('wht_v3.py'))
        self.script['META_SECRET'] = self.secret

    @lru_cache(maxsize = 256)
    def positions(self, index):
        permutation = self.script['build_permutation'](512, int(index))
        position = np.flatnonzero(permutation < 128)
        # assert len(position) == 128
        return position

    def encode(self,voice,index):
        signal = np.pad(floatToInts(voice).astype(np.int64), (0, 192))
        encrypted = self.script['encrypt_chunk'](signal, meat, int(index))
        words = np.asarray(encrypted, dtype = '<i4')[self.positions(index)]
        return intToFloats(np.pad(words.view('<i2'), (0, 64)))

    def decode(self,wire,index):
        encrypted = np.frombuffer(floatToInts(wire)[:256].tobytes(), dtype='<i4')
        k1, k2 = self.script['derive_key1_key2'](self.secret, int(index))
        key, _ = self.script['build_key_norm_from_key1_key2'](k1, k2, 512)
        base = self.script['float32_array_to_uint32_words'](key).copy()
        base[self.positions(index)] = encrypted.view('<u4')
        restored = self.script['decrypt_chunk'](base.view('<i4'), meat, int(index))[:PAYLOAD_SIZE]
        return intToFloats(np.clip(restored, -32768, 32767))

    def close(self):pass
