import time
import numpy as np
from .adapter import Cipher


def main():
    tx, rx, wrong = Cipher(4444), Cipher(4444), Cipher(4445)
    rng = np.random.default_rng(5)
    signal = rng.integers(-32768, 32768, size=320, dtype=np.int16).astype(np.float32) / 32768.0
    first = tx.encode(signal, 0)
    assert np.array_equal(rx.decode_frame(first, 0), signal)
    assert np.array_equal(tx.encode(signal, 123), tx.encode(signal, 123))
    assert not np.array_equal(tx.encode(signal, 0), tx.encode(signal, 1))
    assert not np.array_equal(wrong.decode_frame(first, 0), signal)
    assert np.all(rx.decode_lost(2) == 0)
    start = time.perf_counter()
    for i in range(5000):
        tx.encode(signal, i)
    elapsed = time.perf_counter() - start
    print('PASS: AES-256-CTR XOR PCM16; 5000 frames in %.3fs; %.3f ms/frame' % (elapsed, elapsed / 5))


if __name__ == '__main__':
    main()
