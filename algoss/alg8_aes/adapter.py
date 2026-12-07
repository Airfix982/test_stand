
import hashlib
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher as AESCipher, algorithms, modes


class Cipher:
    encode_batch_size = 1

    def __init__(self, secret=4444):
        self.key = hashlib.sha256(str(secret).encode()).digest()

    def transform(self, voice, index, decrypt=False):
        pcm = np.clip(np.rint(np.clip(np.asarray(voice, dtype=np.float64), -1, 1) * 32768), -32768, 32767).astype('<i2')
        if (pcm.shape != (320,)):
            raise ValueError('Expected 320 samples')
        index = int(index)
        iv = hashlib.sha256(self.key + b'ALG8-CBC-IV' + index.to_bytes(8, 'big')).digest()[:16]
        cipher = AESCipher(algorithms.AES(self.key), modes.CBC(iv))
        operation = cipher.decryptor() if decrypt else cipher.encryptor()
        result = operation.update(pcm.tobytes()) + operation.finalize()
        return np.frombuffer(result, dtype='<i2').astype(np.float32) / 32768.0

    def encode(self, voice, index):
        return self.transform(voice, index)

    def decode_frame(self, wire, index):
        return self.transform(wire, index, True)

    def decode_lost(self, index):
        return np.zeros(320, dtype=np.float32)

    def close(self):
        pass
