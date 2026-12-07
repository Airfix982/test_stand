import hashlib
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher as AESCipher, algorithms, modes


class Cipher:
    encode_batch_size = 1

    def __init__(self, secret=4444):
        key = hashlib.sha256(str(secret).encode('utf-8')).digest()
        self.aes = algorithms.AES(key)

    def transform(self, voice, index):
        pcm = np.clip(np.rint(np.clip(np.asarray(voice, dtype=np.float64), -1, 1) * 32768), -32768, 32767).astype('<i2')
        if (pcm.shape != (320,)):
            raise ValueError('Expected exactly 320 PCM samples')
        index = int(index)
        if (index < 0):
            raise ValueError('Negative frame index')
        counter = (index * 40).to_bytes(16, 'big')
        encryptor = AESCipher(self.aes, modes.CTR(counter)).encryptor()
        keyStream = encryptor.update(bytes(pcm.nbytes)) + encryptor.finalize()
        encrypted = np.bitwise_xor(pcm.view(np.uint8), np.frombuffer(keyStream, dtype=np.uint8)).view('<i2')
        return encrypted.astype(np.float32) / 32768.0

    def encode(self, voice, index):
        return self.transform(voice, index)

    def decode_frame(self, wire, index):
        return self.transform(wire, index)

    def decode_lost(self, index):
        return np.zeros(320, dtype=np.float32)

    def close(self):
        pass
