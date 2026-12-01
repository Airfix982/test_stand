from collections import OrderedDict
import numpy as np

from algoss.alg7_kra.chaos_system import ChaosSystem


class ChaosKeyCursor:
    def __init__(self, secret=4444, bitsPerFrame=174, warmup=4444, k=66.0, beta=1.44, cacheFrames=256, maxSkipFrames=1_000_000):
        self.bitsPerFrame = int(bitsPerFrame)
        self.cacheFrames = int(cacheFrames)
        self.maxSkipFrames = int(maxSkipFrames)
        self.chaos = ChaosSystem(warmup = warmup, k=k, secret=secret, beta=beta)
        self.nextIndex = 0
        self.cache = OrderedDict()  #  frame index -> packed key bytes

    def getKeyForFrame(self, index):
        index = int(index)
        if (index < 0):
            raise ValueError("frame index mb >0: %d" % index)
        packed = self.cache.get(index)
        if (packed is not None):
            return self.unpack(packed)
        if (index < self.nextIndex):
            oldest = next(iter(self.cache), self.nextIndex)
            raise RuntimeError("dko frame %d older than cached window [%d, %d] " % (index, oldest, self.nextIndex - 1))
        gap = index - self.nextIndex
        if (gap > self.maxSkipFrames):
            raise RuntimeError("dko froward jump %d frames exceed maxSkipFrames=%d" % (gap, self.maxSkipFrames))
        while self.nextIndex <= index:
            bits = self.chaos.next_bits(self.bitsPerFrame)
            self.cache[self.nextIndex] = np.packbits(bits, bitorder="big").tobytes()
            self.nextIndex += 1
            if len(self.cache) > self.cacheFrames:
                self.cache.popitem(last=False)
        return self.unpack(self.cache[index])

    def unpack(self, packed):
        return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="big")[:self.bitsPerFrame].copy()