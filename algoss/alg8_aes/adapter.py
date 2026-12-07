
import hashlib
import hmac
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag


class Cipher:
    encode_batch_size = 1

    def __init__(self, secret=4444):
        self.key = hashlib.sha256(str(secret).encode()).digest()
        self.aes = AESGCM(self.key)

    def transform(self, voice, index, decrypt=False):
        pcm = np.clip(np.rint(np.clip(np.asarray(voice, dtype=np.float64), -1, 1) * 32768), -32768, 32767).astype('<i2')
        if (pcm.shape != (320,)):
            raise ValueError('Expected 320 samples')
        index = int(index)
        frame_id = index.to_bytes(8, 'big')
        nonce = hmac.new(self.key, b'ALG8-GCM-NONCE' + frame_id, hashlib.sha256).digest()[:12]

        if not decrypt:
            result = self.aes.encrypt(nonce, pcm[:312].tobytes(), frame_id)
            return np.frombuffer(result, dtype='<i2').astype(np.float32) / 32768.0

        try:
            result = self.aes.decrypt(nonce, pcm.tobytes(), frame_id)
        except InvalidTag:
            return np.random.default_rng(index).uniform(-0.6, 0.6, 320).astype(np.float32)

        out = np.zeros(320, dtype=np.float32)
        out[:312] = np.frombuffer(result, dtype='<i2').astype(np.float32) / 32768.0
        return out

    def encode(self, voice, index):
        return self.transform(voice, index)

    def decode_frame(self, wire, index):
        return self.transform(wire, index, True)

    def decode_lost(self, index):
        return np.zeros(320, dtype=np.float32)

    def close(self):
        pass
