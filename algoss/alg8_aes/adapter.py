import hashlib
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher as AESCipher, algorithms, modes


class Cipher:
    encode_batch_size = 1

    def __init__(self, secret=4444):
        key = hashlib.sha256(str(secret).encode('utf-8')).digest()
        self.aes = algorithms.AES(key)

    def transform(self, voice, decrypt=False):
        pcm = np.clip(np.rint(np.clip(np.asarray(voice, dtype=np.float64), -1, 1) * 32768), -32768, 32767).astype('<i2')
        cipher = AESCipher(self.aes, modes.ECB())
        operation = cipher.decryptor() if decrypt else cipher.encryptor()
        result = operation.update(pcm.tobytes()) + operation.finalize()
        return np.frombuffer(result, dtype='<i2').astype(np.float32) / 32768.0

    def encode(self, voice, index):
        return self.transform(voice)

    def decode_frame(self, wire, index):
        return self.transform(wire, True)

    def decode_lost(self, index):
        return np.zeros(320, dtype=np.float32)

    def close(self):
        pass
