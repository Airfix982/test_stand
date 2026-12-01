from collections import OrderedDict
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
        try:
            self.script = load_source(Path(__file__).with_name('emd_v3.py'))
        except ModuleNotFoundError as e:
            raise
        self.seed = int.from_bytes(hashlib.sha256(str(secret).encode()).digest()[:8], 'big')
        x0, y0, self.r1, self.r2 = (self.script["derive_2dclm_params_from_chunk_index"](0, self.seed))
        x, y = self.script["generate_2dclm"](1, x0, y0, self.r1, self.r2, burn_in=1000)
        self.last_xy = (float(x[0]), float(y[0]))
        self.next_index = 0
        self.cache = OrderedDict()
        self.cache_frames = 256

    def state_for_frame(self, index):
        index = int(index)
        if index < 0:
            raise ValueError(f"frame index < 0: {index}")
        if index in self.cache:
            return self.cache[index]
        if index < self.next_index:
            raise RuntimeError(f"frame {index} older than retained {self.cache_frames}-frame window")

        if index - self.next_index > 20000:
            raise RuntimeError(f"sgitted ALG5 frame jump: {index - self.next_index}")

        while self.next_index <= index:
            i = self.next_index
            self.cache[i] = self.last_xy
            x, y = self.script["generate_2dclm"](PAYLOAD_SIZE, *self.last_xy,self.r1,self.r2,burn_in=0 if i == 0 else 1)
            self.last_xy = (float(x[-1]), float(y[-1]))
            self.next_index += 1

            if len(self.cache) > self.cache_frames:
                self.cache.popitem(last=False)

        return self.cache[index]


    def encode(self,voice,index):
        x0, y0 = self.state_for_frame(index)
        y = self.script['encrypt_chunk'](floatToInts(voice).astype(np.int64), int(index), self.seed, meat, 320, 1, 'xor', 3, x0, y0, self.r1, self.r2)
        return intToFloats(y)

    def decode(self,wire,index):
        x0, y0 = self.state_for_frame(index)
        y=self.script['decrypt_chunk'](floatToInts(wire).astype(np.int64), int(index), self.seed, meat, 320, 1, 'xor', 3, x0, y0, self.r1, self.r2)
        return intToFloats(y)
    
    def close(self):pass
