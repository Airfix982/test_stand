from dataclasses import dataclass
from scipy.signal import find_peaks, firwin
import numpy as np
import time
from scipy.fft import next_fast_len, rfft, irfft

SEEDS = [30015, 34260, 34763, 30724, 33147, 32761, 31392, 34460, 50419, 50861, 50480, 50640, 50845, 50066, 50891, 50624, 50064, 50770, 50653, 50481, 50785, 50305, 50253, 50154, 50670, 50698, 50097, 50393, 50085, 50656, 50853, 50897, 50472, 50896, 50712, 50833, 50408, 50939, 50635, 50098, 50921, 50241, 50963, 50375, 50747, 50639, 50682, 50959, 50035, 50637, 50722, 50884, 50675, 50623, 50037, 50730, 50311, 50353, 50791, 50511, 50029, 50892, 50379, 50317]


RATE = 20000
GUARD_SAMPLES=80
FRAME_SAMLES = 400
DATA_SAMPLES=320
SPINNER_SIZE=64
TAPS = firwin(31,[300,3400], fs = RATE, pass_zero=False)
HALF_DETECTOR = (len(TAPS)-1)//2

ACQUIRE_CONFIRM = 8;
GUARDS_CHAIN_RADIUS = 8
GUARD_CYCLE_SIZE = 64
ACQUIRE_SCAN_SAMPLES = 640
GAP_RECOVERY_RADIUS=16

SEARCH_WINDOW_FRAMES = 32

ACQUIRE_THRESHOLD = 0.28
MARGIN_COD = 0.04
WALL_ALPHA=0.08
PERIOD_ALPHA=0.02
GAP_RECOVERY_INTERPOL = 4

TRACK_ST_TRASH=0.7
TRACK_RADIUS = 72
TRACK_TRESHOLD = 0.2
MARGIN_TO_CHANGE_PHASE = 0.08
TRACK_CONFIRM = 3
TRACK_LOOKUP_FRAMES=20
CHAIN_RADIUS=8
MAX_STABLE_DISC_FRAMES=24
MIN_WIDE_STABLE_CORRELATION=0.38
MAX_PREDICT_ERR_FRAMES=3.5
MAX_PLD_ADJ=64
MAX_TIME_SHIFT=24
GAP_RECOVERY_MAX_FRAMES=64
GAP_RECOVERY_THRESHOLD=0.28
GAP_RECOVERY_MARGIN=0.04
GAP_RECOVERY_CONFIRM=3
GAP_RECOVERY_COHERENCE=8
GAP_RECOVERY_ALLOW_ESTIMATED=True
GAP_RECOVERY_MAX_STABLE_PREDICT_ERROR=1.0
MIN_WIDE_STABLE_CORRELATION=0.38
TRACK_CONTINUITY_RADIUS=16


REAQCQ_CONFIRM=3
# @dataclass
# class SyncConfig:
#     rate: int = 20000
#     frameSamples: int = 400
#     dataSamples: int = 320
#     guardSamples: int = 80
#     acquireThreshold: float = 0.28
#     acquireConfirm: int = 8
#     reacquireConfirm: int = 3
#     trackThreshold: float = 0.2
#     trackRadius: int = 72
#     trackConfirm: int = 3
#     trackRecoveryRadius: int = 128
#     guardsChainRadius: int = 8




def getGuards():
    guards = []
    for seed in SEEDS: # мб каунт добавить
        sig = np.convolve(np.random.default_rng(seed).choice( ( -1.0, 1.0 ), size=GUARD_SAMPLES+30 ), TAPS, mode= 'same') [15:15 + GUARD_SAMPLES]
        edge = min( 6, GUARD_SAMPLES//4 )
        if edge:
            ed = np.sin( np.linspace(0, np.pi/2, edge) ) ** 2
            window = np.ones(GUARD_SAMPLES)
            window[:edge] = ed
            window[-edge:] = ed[::-1]
            sig *= window
        guards.append((sig / np.sqrt(np.mean( sig ** 2) + 1e-12)).astype(np.float32))
    return np.stack(guards)

class Buffer:
    def __init__(self):
        self.firstIndex = 0
        self.samples = np.empty(0,dtype=np.float32)

    def append(self, data):
        data = np.asarray(data, dtype=np.float32)
        if(len(data) > 0):
            self.samples = np.concatenate((self.samples, data))

    def part(self, start, end):
        if (start < self.firstIndex or end > self.end or end < start):
            return None
        return self.samples[start - self.firstIndex : end - self.firstIndex]

    @property
    def end(self):
        return len(self.samples) + self.firstIndex

    def discardBefore(self, index):
        index = min(max(index, self.firstIndex), self.end)
        n = index - self.firstIndex
        if n:
            self.samples = self.samples[n:]
            self.firstIndex = index


class Synchronizer:
    def __init__(self, onFrame=None, onEvent=None):
        self.guards = getGuards()
        self.buffer = Buffer()
        self.endIndex=0
        self.end = None
        self.state = "search"
        self.lastCheckedAcquire=None
        self.taps = TAPS.astype(np.float32)
        self.half = (len(self.taps) - 1)//2
        self.detectors = np.stack([np.convolve(guard, self.taps, mode='same') for guard in self.guards]).astype(np.float32)
        self.detectorNorms = np.linalg.norm(self.detectors, axis=1)
        self.fft = {}
        self.stats = {'frames_ok': 0, 'frames_lost': 0, 'acquisitions': 0, 'reacquisitions': 0, 'track_misses': 0, 'spinner_mismatches': 0}
        self.onFrame = onFrame or (lambda *args:None)
        self.lastGuard=None
        self.lastFrame=-1
        self.onEvent = onEvent or (lambda *args: None)
        self.episodeWall = None
        self.endWall = None
        self.endIndex = 0
        self.lastReacquireCheckedHigh = None
        self.lastReacquireSearchEnd = -1
        self.periodEstimate = 400.0

    def push(self, smples, end=None):
        smples = np.asarray(smples, dtype=np.float32)
        if (len(smples) < 1) :
            return
        self.buffer.append(smples)
        self.endIndex = self.buffer.end
        self.endWall = time.monotonic() if end is None else end
        while(True):
            if(self.state=="search"):
                isGoing = self.acquire()
            elif(self.state == 'locked'):
                isGoing = self.track()
            else:
                isGoing = self.reacquire()
            if not isGoing:
                break
        self.close()

    def reacquire(self):
        if self.buffer.end - self.lastReacquireSearchEnd < FRAME_SAMLES:
            return False
        self.lastReacquireSearchEnd = self.buffer.end
        confirmSpan = GUARD_SAMPLES + (REAQCQ_CONFIRM - 1) * (FRAME_SAMLES + CHAIN_RADIUS)
        if len(self.buffer.samples) < confirmSpan:
            return False
        high = self.buffer.end - confirmSpan
        prev = self.lastReacquireCheckedHigh
        low = max(self.buffer.firstIndex, self.lastGuard + FRAME_SAMLES // 2 if self.lastGuard is not None else self.buffer.firstIndex, self.buffer.end - SEARCH_WINDOW_FRAMES * FRAME_SAMLES, (prev + 1) if prev is not None else self.buffer.firstIndex)
        if low > high:
            return False
        self.lastReacquireCheckedHigh = high
        chains = self.findChains(low, high, ACQUIRE_THRESHOLD, REAQCQ_CONFIRM)
        if not chains:
            return False
        candidates = []
        for chain in chains:
            frameIndex, predicted = self.getFrameIndex(chain['phase'], chain['pos'])
            if frameIndex is None:
                continue
            predictionError = abs(frameIndex - predicted)
            limit = MAX_STABLE_DISC_FRAMES if chain["min_corr"] >= MIN_WIDE_STABLE_CORRELATION else MAX_PREDICT_ERR_FRAMES
            if predictionError > limit:
                continue
            candidates.append({'train': chain, 'frame': frameIndex, 'predicted': predicted, 'prediction_error': predictionError})
        if not candidates:
            return False
        strong = [c for c in candidates if c["train"].get("min_corr", 0.0) >= TRACK_ST_TRASH]
        if strong:
            best = min(strong, key=lambda c: (c["prediction_error"], -c["train"]["min_corr"], -c["train"]["score"]))
        else:
            best = min(candidates, key=lambda c: (c["prediction_error"], -c["train"]["score"], c["train"]["pos"]))
        chain = best['train']
        frameIndex = best['frame']
        guardPos = chain['pos']
        oldFrame = self.lastFrame
        oldGuard = self.lastGuard
        gap = frameIndex - oldFrame
        timingDiscontinuity = abs((guardPos - oldGuard) - gap * FRAME_SAMLES) > MAX_TIME_SHIFT
        if best['prediction_error'] <= GAP_RECOVERY_MAX_STABLE_PREDICT_ERROR:
            recovery = self.recoverGap(oldFrame=oldFrame, oldGuard=oldGuard, newFrame=frameIndex, newGuard=guardPos, newGuardCorr=chain['score'])
            gapRecoveryAttempted = True
        else:
            for n in range(oldFrame + 1, frameIndex):
                self.say(n, None, 'lost', reason='reacquire_anchor_uncertain')
            pld = self.pldAt(guardPos)
            stableStatus = 'ok' if pld is not None else 'lost'
            self.say(frameIndex, pld.copy() if pld is not None else None, stableStatus, guard_pos=guardPos, corr=chain['score'], recovered_gap=False, reason='' if stableStatus == 'ok' else 'stable_pld_missing')
            recoveredCount = 1 if stableStatus == 'ok' else 0
            recovery = {'recovered': recoveredCount, 'lost': gap - recoveredCount, 'detected_guards': 0, 'estimated_guards': 0}
            gapRecoveryAttempted = False
        self.periodEstimate = float(FRAME_SAMLES)
        self.lastGuard = guardPos
        self.lastFrame = frameIndex
        self.alignPredictor(frameIndex, guardPos, hard=True)
        self.state = 'locked'
        self.lastReacquireCheckedHigh = None
        self.stats['reacquisitions'] += 1
        self.event('reacquired', guard_pos=guardPos, recovered_frame=frameIndex, spinner_phase=chain['phase'] % SPINNER_SIZE, super_phase=chain['phase'] // SPINNER_SIZE, guard_code=chain['phase'], predicted_frame=best['predicted'], prediction_error_frames=best['prediction_error'], gap_frames=max(0, frameIndex - oldFrame - 1), gap_recovery_attempted=gapRecoveryAttempted, gap_recovered=recovery['recovered'], gap_lost=recovery['lost'], detected_gap_guards=recovery['detected_guards'], estimated_gap_guards=recovery['estimated_guards'], timing_discontinuity=timingDiscontinuity)
        return True

    def track(self, final=False):
        frameIndex = self.lastFrame+1
        expectedPosition = self.lastGuard + self.periodEstimate
        if(final):
            if(self.buffer.end < expectedPosition + GUARD_SAMPLES):
                return False
            low = max(self.buffer.firstIndex, expectedPosition - TRACK_RADIUS)
            high = min(expectedPosition + TRACK_RADIUS, self.buffer.end - GUARD_SAMPLES)
            if high < low:
                return False
        else:
            needEnd = expectedPosition + TRACK_RADIUS + GUARD_SAMPLES
            if(self.buffer.end < needEnd):
                return False
            low = expectedPosition - TRACK_RADIUS
            high = expectedPosition + TRACK_RADIUS
        expectedPhase = frameIndex % GUARD_CYCLE_SIZE
        expectedGuardPosition, expectedCorrelation, expectedMargin = self.getBestExpectedGuard(expectedPhase, low, high)
        samePosPhase = None
        samePosCorrelation = 0.0
        if(expectedGuardPosition is not None):
            peak = getattr(self, '_lastExpectedPeak', None)
            if(peak is not None and peak[0] == int(expectedGuardPosition)):
                sameScores = peak[1]
            else:
                _, samePoses = self.correlationRange(expectedGuardPosition, expectedGuardPosition)
                sameScores = samePoses[:, 0] if samePoses is not None else None
            if sameScores is not None:
                samePosPhase = int(np.argmax(sameScores))
                samePosCorrelation = float(sameScores[samePosPhase])
        crossed = expectedGuardPosition is not None and samePosPhase is not None and (samePosPhase != expectedPhase) and (samePosCorrelation >= TRACK_TRESHOLD) and (samePosCorrelation - expectedCorrelation >= MARGIN_TO_CHANGE_PHASE)
        shiftedConfirmed = False
        nextExpectedCorrelation = None
        nextObservedCorrelation = None
        nextExpectedGuardPos = None
        if(crossed and (not final)):
            nextExpectedPosition = expectedPosition + float(FRAME_SAMLES)
            nextNeedEnd = nextExpectedPosition + TRACK_RADIUS + GUARD_SAMPLES
            if(self.buffer.end < nextNeedEnd):
                return False
            nextLow = nextExpectedPosition - TRACK_RADIUS
            nextHigh = nextExpectedPosition + TRACK_RADIUS
            nextExpectedPhase = (expectedPhase + 1) % GUARD_CYCLE_SIZE
            nextObservedPhase = (samePosPhase + 1) % GUARD_CYCLE_SIZE
            nextExpectedGuardPos, nextExpectedCorrelation , _ = self.getBestExpectedGuard(nextExpectedPhase, nextLow, nextHigh)
            if(nextExpectedGuardPos is not None):
                _, nextSameCorrs = self.correlationRange(nextExpectedGuardPos, nextExpectedGuardPos)
                if (nextSameCorrs is not None):
                    nextScores = nextSameCorrs[:, 0]
                    nextObservedCorrelation = float(nextScores[nextObservedPhase])
            if(nextObservedCorrelation is not None):
                shiftedConfirmed = nextObservedCorrelation >= TRACK_TRESHOLD and nextObservedCorrelation - nextExpectedCorrelation >= MARGIN_TO_CHANGE_PHASE
        if(crossed and shiftedConfirmed):
            self.lastReacquireCheckedHigh = None
            self.state = 'reacquire'
            self.stats['track_misses']+=1
            self.stats['spinner_mismatches'] += 1
            self.event('spinner_mismatch', expected_frame=frameIndex, expected_phase=expectedPhase, expected_corr=expectedCorrelation, expected_margin=expectedMargin, observed_phase=samePosPhase, guard_pos=expectedGuardPosition, corr=samePosCorrelation, expected_guard_pos=expectedGuardPosition, expected_guard_error=float(expectedGuardPosition - expectedPosition) if expectedGuardPosition is not None else None, observed_guard_error=float(expectedGuardPosition - expectedPosition) if expectedGuardPosition is not None else None, next_expected_guard_pos=nextExpectedGuardPos, next_expected_corr=nextExpectedCorrelation, next_observed_corr=nextObservedCorrelation, phase_shift_confirmed=True)
            return True
        candidateTimingError = float(expectedGuardPosition - expectedPosition) if expectedGuardPosition is not None else None
        candidateTrusted = expectedGuardPosition is not None and expectedCorrelation >= TRACK_TRESHOLD and abs(candidateTimingError) <= TRACK_CONTINUITY_RADIUS
        if candidateTrusted:
            guardPosition = expectedGuardPosition
            corr = expectedCorrelation
        else:
            stable, needMore = self.findConfirmedTrackStableGuard()
            if needMore:
                return False
            if stable is not None:
                oldFrame = self.lastFrame
                oldGuard = self.lastGuard
                stableFrame = stable['frame']
                stableGuard = stable['guard_pos']
                recovery = self.recoverGap(oldFrame=oldFrame, oldGuard=oldGuard, newFrame=stableFrame, newGuard=stableGuard, newGuardCorr=stable['corr'])
                timelineDelta = stableGuard - oldGuard - (stableFrame - oldFrame) * FRAME_SAMLES
                self.lastFrame = stableFrame
                self.lastGuard = stableGuard
                self.alignPredictor(stableFrame, stableGuard, hard=abs(timelineDelta) > MAX_TIME_SHIFT)
                self.event('track_gap_recovered', suspect_frame=frameIndex, suspect_expected_phase=expectedPhase, suspect_corr=expectedCorrelation, suspect_guard_pos=expectedGuardPosition, suspect_timing_error=candidateTimingError, old_frame=oldFrame, old_guard_pos=oldGuard, anchor_frame=stableFrame, anchor_guard_pos=stableGuard, anchor_corr=stable['corr'], anchor_timing_error=stable['timing_error'], confirm_positions=stable['chain_positions'], confirm_corrs=stable['chain_corrs'], gap_recovered=recovery['recovered'], gap_lost=recovery['lost'], detected_gap_guards=recovery['detected_guards'], estimated_gap_guards=recovery['estimated_guards'], timeline_delta_samples=timelineDelta)
                return True
            anyPosition, anyPhase, anyCorrelation = self.bestAnyGuard(low, high)
            self.lastReacquireCheckedHigh = None
            self.state = 'reacquire'
            self.stats['track_misses'] += 1
            self.event('track_miss', expected_frame=frameIndex, expected_guard=expectedPosition, expected_phase=expectedPhase, expected_corr=expectedCorrelation, expected_margin=expectedMargin, expected_guard_pos=expectedGuardPosition, expected_guard_error=candidateTimingError, best_phase=anyPhase, best_guard_pos=anyPosition, best_corr=anyCorrelation, reason='no_confirmed_track_chain')
            return True
        observedPeriod = guardPosition - self.lastGuard
        timingError = guardPosition - expectedPosition
        wall = self.wallAt(guardPosition)
        predictedFrame = self.predictFrame(wall)
        pld, pldCorrection = self.pldBetweenGuards(guardPosition)
        damaged = pld is None
        self.say(frameIndex, None if damaged else pld, 'lost' if damaged else 'ok', guard_pos=guardPosition, corr=corr, timing_error_samples=float(timingError), observed_period=float(observedPeriod), period_estimate=float(self.periodEstimate), predicted_frame=predictedFrame, core_input_samples='' if pldCorrection is None else DATA_SAMPLES + pldCorrection, core_correction_samples='' if pldCorrection is None else pldCorrection, reason='core_adjust_too_large' if damaged else '')
        if abs(observedPeriod - FRAME_SAMLES) <= 4:
            self.periodEstimate = (1.0 - PERIOD_ALPHA) * self.periodEstimate + PERIOD_ALPHA * observedPeriod
        self.lastGuard = guardPosition
        self.lastFrame = frameIndex
        self.alignPredictor(frameIndex, guardPosition, hard=False)
        return True

    def findConfirmedTrackStableGuard(self):
        if self.lastGuard is None or self.lastFrame < 0:
            return None, False
        confirm = max(2, int(TRACK_CONFIRM))
        confirmSpan = GUARD_SAMPLES + (confirm-1)*(FRAME_SAMLES+CHAIN_RADIUS) + HALF_DETECTOR
        low = max(self.buffer.firstIndex + HALF_DETECTOR, int(self.lastGuard + FRAME_SAMLES//2))
        highAv = self.buffer.end - confirmSpan
        if(highAv < low):
            return None, True

        highLimit= int(self.lastGuard +(TRACK_LOOKUP_FRAMES + 2) * FRAME_SAMLES)

        chains = self.findChains(low, min(highAv, highLimit), TRACK_TRESHOLD, confirm)
        candidates=[]
        for chain in chains:
            frameIndex, predicted = self.getFrameIndex(chain["phase"], chain["pos"])
            if(frameIndex is None or frameIndex <= self.lastFrame):
                continue

            ahead = frameIndex - self.lastFrame
            if(ahead > TRACK_LOOKUP_FRAMES + 2):
                continue

            prederror = abs(frameIndex - predicted)
            if(prederror > (MAX_STABLE_DISC_FRAMES if chain["min_corr"] >= MIN_WIDE_STABLE_CORRELATION else MAX_PREDICT_ERR_FRAMES)):
                continue

            physicalGap= chain['pos'] - self.lastGuard
            delta = physicalGap - ahead * FRAME_SAMLES

            candidates.append({
                            "frame": frameIndex, "guard_pos": chain["pos"], "corr": chain["score"],
                            "min_corr": chain["min_corr"], "margin": chain["min_margin"],
                            "predicted": predicted, "prediction_error": prederror,
                            "timing_error": float(delta), "timeline_delta": float(delta),
                            "chain_positions": chain["positions"], "chain_corrs": chain["corrs"],
                        })
        strong = [c for c in candidates if c["min_corr"] >= TRACK_ST_TRASH]
        if(strong):
            best = min(strong, key=lambda c: (c["prediction_error"], -c["min_corr"], -c["corr"]))
            return best, False
        if (not highAv >= highLimit):
            return None, True
        if(candidates):
            cons = [c for c in candidates if c["prediction_error"] <= MAX_STABLE_DISC_FRAMES and c["min_corr"] >= MIN_WIDE_STABLE_CORRELATION or c["prediction_error"] <= MAX_PREDICT_ERR_FRAMES]
            if(cons):
                best = min(cons, key = lambda c: (c["prediction_error"], -c["corr"], -c["margin"]))
                return best, False
        return None, False


    def getFrameIndex(self, phase, guardPosition):
        if self.lastGuard is None or self.lastFrame < 0:
            return int(phase), float(phase)
        predicted = self.lastFrame + (guardPosition - self.lastGuard) / self.periodEstimate
        cycle = GUARD_CYCLE_SIZE
        candidates = [phase + (int(round((predicted - phase) / cycle)) + dk) * cycle for dk in (-1, 0, 1)]
        valid = [n for n in candidates if n > self.lastFrame]
        if not valid:
            return None, float(predicted)
        best = min(valid, key=lambda n: (abs(n - predicted), n))
        if abs(best - predicted) > MAX_STABLE_DISC_FRAMES:
            return None, float(predicted)
        return int(best), float(predicted)


    def pldBetweenGuards(self, gardPosition):
        if(self.lastGuard is None):
            return (self.pldAt(gardPosition),0)
        return self.pldBetweenPositoins(self.lastGuard, gardPosition)

    def pldBetweenPositoins(self, prevGardPosition, guardPosition):
        pld = self.buffer.part(prevGardPosition + GUARD_SAMPLES, guardPosition)
        if(pld is None or len(pld) < 2):
            return(None, None)
        correction = len(pld) - DATA_SAMPLES
        if abs(correction) > MAX_PLD_ADJ:
            return (None, correction)
        if len(pld) == DATA_SAMPLES:
            return (pld.copy(), 0)
        normalized = np.interp(np.linspace(0.0, len(pld) - 1.0, DATA_SAMPLES), np.arange(len(pld), dtype=np.float64), pld).astype(np.float32)
        return (normalized, correction)

    def predictFrame(self, wall):
        if wall is None or self.episodeWall is None:
            return None
        return (wall - self.episodeWall) / (FRAME_SAMLES / RATE)



    def bestAnyGuard(self, lwo, high):
        positions, correlation = self.correlationRange(lwo, high)
        if(positions is None):
            return (None, None, 0.0)
        cod, index = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
        return (int(positions[index]), int(cod), float(correlation[cod, index]))


    def recoverGap(self, oldFrame, oldGuard, newFrame, newGuard, newGuardCorr):
        gap = newFrame - oldFrame
        if gap <= 0:
            return {'emitted': 0, 'recovered': 0, 'lost': 0, 'detected_guards': 0, 'estimated_guards': 0}
        if gap > GAP_RECOVERY_MAX_FRAMES:
            for frameIdx in range(oldFrame + 1, newFrame):
                self.say(frameIdx, None, 'lost', reason='gap_too_huge_for_recovery')
            core = self.pldAt(newGuard)
            status = 'ok' if core is not None else 'lost'
            self.say(newFrame, core.copy() if core is not None else None, status, guard_pos=newGuard, corr=newGuardCorr, recovered_gap=False, guard_source='anchor', reason='' if status == 'ok' else 'anchor_core_missing')
            recovered = 1 if status == 'ok' else 0
            return {'emitted': gap, 'recovered': recovered, 'lost': gap - recovered, 'detected_guards': 0, 'estimated_guards': 0}
        positions = {oldFrame: int(oldGuard), newFrame: int(newGuard)}
        sources = {oldFrame: 'stable', newFrame: 'stable'}
        correlations = {oldFrame: None, newFrame: float(newGuardCorr)}
        span = float(newGuard - oldGuard)
        delta = span - gap * FRAME_SAMLES
        if abs(delta) >= FRAME_SAMLES - MAX_TIME_SHIFT:
            recovered = 0
            lost = 0
            for frameIdx in range(oldFrame + 1, newFrame):
                self.say(frameIdx, None, "lost", reason="whole_frame_timeline_gap")
                lost += 1

            core = self.pldAt(newGuard)
            status = "ok" if core is not None else "lost"
            self.say(
                newFrame, core.copy() if core is not None else None, status,
                guard_pos=newGuard, corr=newGuardCorr, recovered_gap=True,
                guard_source="stable", timeline_delta_samples=float(delta),
                reason="" if status == "ok" else "stable_pld_missing"
            )
            recovered += int(status == "ok")
            lost += int(status != "ok")
            return {"emitted": gap, "recovered": recovered, "lost": lost, "detected_guards": 0, "estimated_guards": 0}
        candidates = {}
        allowPnRefinement = gap > GAP_RECOVERY_INTERPOL
        if allowPnRefinement:
            for frameIdx in range(oldFrame + 1, newFrame):
                predictedPos = oldGuard + (frameIdx - oldFrame) / gap * span
                phase = frameIdx % GUARD_CYCLE_SIZE
                guardPos, corr, margin = self.getBestExpectedGuard(phase, predictedPos - GAP_RECOVERY_RADIUS, predictedPos + GAP_RECOVERY_RADIUS)
                if guardPos is None or corr < GAP_RECOVERY_THRESHOLD or margin < GAP_RECOVERY_MARGIN:
                    continue
                candidates[frameIdx] = {'pos': int(guardPos), 'corr': float(corr), 'margin': float(margin), 'offset': float(guardPos - predictedPos)}
        accepted = set()
        if candidates:
            run = []
            runOffsets = []
            def flushRun():
                if len(run) >= GAP_RECOVERY_CONFIRM:
                    accepted.update(run)
            previousFrame = None
            for frameIdx in range(oldFrame + 1, newFrame):
                candidate = candidates.get(frameIdx)
                if candidate is None:
                    flushRun()
                    run = []
                    runOffsets = []
                    previousFrame = None
                    continue
                offset = candidate['offset']
                if previousFrame is not None and frameIdx == previousFrame + 1:
                    prospectiveOffsets = runOffsets + [offset]
                    spread = max(prospectiveOffsets) - min(prospectiveOffsets)
                    if spread <= GAP_RECOVERY_COHERENCE:
                        run.append(frameIdx)
                        runOffsets.append(offset)
                    else:
                        flushRun()
                        run = [frameIdx]
                        runOffsets = [offset]
                else:
                    flushRun()
                    run = [frameIdx]
                    runOffsets = [offset]
                previousFrame = frameIdx
            flushRun()
        for frameIdx in sorted(accepted):
            candidate = candidates[frameIdx]
            positions[frameIdx] = candidate['pos']
            sources[frameIdx] = 'detected'
            correlations[frameIdx] = candidate['corr']
        anchorFrames = sorted(positions)
        for leftIndex in range(len(anchorFrames) - 1):
            leftFrame = anchorFrames[leftIndex]
            rightFrame = anchorFrames[leftIndex + 1]
            leftPos = positions[leftFrame]
            rightPos = positions[rightFrame]
            spanFrames = rightFrame - leftFrame
            for frameIdx in range(leftFrame + 1, rightFrame):
                if frameIdx in positions:
                    continue
                alpha = (frameIdx - leftFrame) / spanFrames
                estimatedPos = int(round(leftPos + alpha * (rightPos - leftPos)))
                positions[frameIdx] = estimatedPos
                sources[frameIdx] = 'estimated'
                correlations[frameIdx] = None
        recovered = 0
        lost = 0
        for frameIdx in range(oldFrame + 1, newFrame + 1):
            prevGuardPos = positions[frameIdx - 1]
            guardPos = positions[frameIdx]
            core, correction = self.pldBetweenPositoins(prevGuardPos, guardPos)
            usesEstimate = sources[frameIdx - 1] == 'estimated' or sources[frameIdx] == 'estimated'
            canUse = core is not None and (GAP_RECOVERY_ALLOW_ESTIMATED or not usesEstimate)
            if canUse:
                status = 'ok'
                payload = core
                recovered += 1
            else:
                status = 'lost'
                payload = None
                lost += 1
            self.say(frameIdx, payload, status, guard_pos=guardPos, corr='' if correlations[frameIdx] is None else correlations[frameIdx], recovered_gap=True, guard_source=sources[frameIdx], previous_guard_source=sources[frameIdx - 1], core_input_samples='' if correction is None else DATA_SAMPLES + correction, core_correction_samples='' if correction is None else correction, reason='' if canUse else 'estimated_boundary_not_allowed' if core is not None else 'gap_core_adjust_too_large')
        return {'emitted': gap, 'recovered': recovered, 'lost': lost, 'detected_guards': sum((1 for frameIndex in range(oldFrame + 1, newFrame) if sources[frameIndex] == 'detected')), 'estimated_guards': sum((1 for frameIndex in range(oldFrame + 1, newFrame) if sources[frameIndex] == 'estimated'))}



    def getBestExpectedGuard(self, cod, low, high):
        positions, correlation = self.correlationRange(low, high, codes=[cod])
        if(positions is None):
            return (None, 0.0, 0.0)
        index = int( np.argmax(correlation[0]) )
        value = float(correlation[0, index])
        position = int(positions[index])
        _,allAtPik = self.correlationRange(position, position) 
        if(allAtPik is None):
            return (None, 0.0, 0.0)
        self._lastExpectedPeak = (int(position), allAtPik[:, 0].copy())
        garbage = np.delete(allAtPik[:, 0], cod)
        margin = value - float(np.max(garbage)) if len(garbage)  else 1.0
        return (position, value, margin)
    


    def acquire(self):
        confirmSpan = GUARD_SAMPLES + (ACQUIRE_CONFIRM-1) * (FRAME_SAMLES + CHAIN_RADIUS)
        if(len(self.buffer.samples) < confirmSpan):
            return False

        low = max(self.buffer.firstIndex, self.buffer.end - SEARCH_WINDOW_FRAMES * FRAME_SAMLES, self.lastCheckedAcquire + 1 if self.lastCheckedAcquire is not None else self.buffer.firstIndex)
        high = self.buffer.end - confirmSpan

        if(self.lastCheckedAcquire is not None and (high - self.lastCheckedAcquire) < ACQUIRE_SCAN_SAMPLES):
            return False
        
        if( low > high):
            return False

        self.lastCheckedAcquire = high

        chains = self.findChains(low, high, ACQUIRE_THRESHOLD, ACQUIRE_CONFIRM)
        if(not chains):
            return False

        chain = min(chains, key=lambda ch: ch['pos'])
        guardPosition = chain['pos']
        phase = chain['phase']
        for n in range(phase):
            self.say(n, None, 'lost', reason='before_initial_lock')
        pld = self.pldAt(guardPosition)
        if(pld is None):
            return False
        self.say(phase, pld.copy(), 'ok', guard_pos=guardPosition, corr=chain['score'], timing_error_samples=0.0, observed_period='', period_estimate=float(FRAME_SAMLES), prediscted_frame=phase)
        self.lastFrame = phase
        self.lastGuard = guardPosition
        self.alignPredictor(phase, guardPosition, hard=True)
        self.state='locked'
        self.stats['acquisitions'] += 1
        self.event('acquired', guard_pos=guardPosition, frame=phase, spinner_phase=phase % SPINNER_SIZE, guard_code=phase, corr=chain['score'])
        return True

    def event(self, eventName, **kwargs):
        kwargs['event'] = eventName
        kwargs['state'] = self.state
        self.onEvent(kwargs)

    def alignPredictor(self, frameIndex, guardPosition, hard=False):
        wall = self.wallAt(guardPosition)
        if(wall is None):
            return
        theEpisode = wall - frameIndex * FRAME_SAMLES / RATE
        if(self.episodeWall is None or hard):
            self.episodeWall = theEpisode
        else:
            self.episodeWall = (1.0 - WALL_ALPHA) * self.episodeWall + WALL_ALPHA * theEpisode
            

    def wallAt(self, sampleIndex):
        if(self.endWall is None):
            return None
        return self.endWall - (self.endIndex - sampleIndex)  / RATE

    def pldAt(self, guardPosition): # coreAt
        return self.buffer.part(guardPosition - DATA_SAMPLES, guardPosition)

    def say(self, frameIndex, pld, status, **kwargs):
        output = np.zeros(FRAME_SAMLES, dtype=np.float32)
        if status == "ok" and pld is not None:
            output[:DATA_SAMPLES] = pld
        if status == "ok":
            self.stats["frames_ok"] += 1
        else:
            self.stats["frames_lost"] += 1
        kwargs["guard_code"] = frameIndex % GUARD_CYCLE_SIZE
        self.onFrame(frameIndex, output, status, kwargs)


    def findChains(self, low, high, threshold, confirmCount):
        low, high = int(low), int(high)
        extra = (confirmCount - 1) * FRAME_SAMLES + CHAIN_RADIUS

        positions, correlation = self.correlationRange(low, high + extra)
        if positions is None:
            return []
        allowed = int(np.searchsorted(positions, high, side="right"))
        if allowed < 3:
            return []
        bestCorrelation = np.max(correlation[:, :allowed], axis=0)
        bestCode = np.argmax(correlation[:, :allowed], axis=0)
        peaks, _ = find_peaks(bestCorrelation, height=threshold, distance=max(20, GUARD_SAMPLES // 2))

        chains = []
        firstPosition = int(positions[0])

        for peak in peaks:
            firstPos = int(positions[peak])
            firstCode = int(bestCode[peak])
            firstValue = float(bestCorrelation[peak])

            firstColumn = correlation[:, peak]
            firstMargin = firstValue - float(max(np.max(firstColumn[:firstCode], initial=-1.0), np.max(firstColumn[firstCode + 1:], initial=-1.0)))

            if firstMargin < MARGIN_COD:
                continue

            values = [firstValue]
            margins = [firstMargin]
            positionsFound = [firstPos]

            for j in range(1, confirmCount):
                expectedPos = firstPos + j * FRAME_SAMLES
                expectedCode = (firstCode + j) % GUARD_CYCLE_SIZE
                left = max(0, expectedPos - CHAIN_RADIUS - firstPosition)
                right = min(correlation.shape[1], expectedPos + CHAIN_RADIUS + 1 - firstPosition)
                if left >= right:
                    break
                column = correlation[expectedCode, left:right]
                local = int(np.argmax(column))
                ix = left + local
                value = float(column[local])
                scores = correlation[:, ix]
                margin = value - float(max(np.max(scores[:expectedCode], initial=-1.0), np.max(scores[expectedCode + 1:], initial=-1.0)))
                if value < threshold or margin < MARGIN_COD:
                    break
                positionsFound.append(int(positions[ix]))
                values.append(value)
                margins.append(margin)
            if len(values) == confirmCount:
                chains.append({"pos": firstPos, "phase": firstCode, "score": float(np.mean(values)), "min_margin": float(min(margins)), "positions": positionsFound, "corrs": values, "min_corr": float(min(values))})
        return chains


    def correlationRange(self, low, high, codes=None):
        low, high = int(low), int(high)
        low = max(low, self.buffer.firstIndex + self.half)
        high = min(high, self.buffer.end - self.half - GUARD_SAMPLES)
        if(high < low):
            return (None, None)

        part = self.buffer.part(low - self.half, high + self.half + GUARD_SAMPLES)
        sig = np.ascontiguousarray(np.convolve(part, self.taps, mode='valid'), dtype=np.float32)
        if(len(sig) < GUARD_SAMPLES):
            return (None, None)

        ix = np.arange(GUARD_CYCLE_SIZE) if codes is None else np.asarray( codes,dtype=int )
        templates = self.detectors[ix]
        positions = len(sig) - GUARD_SAMPLES + 1

        if(positions >= 320 and len(ix)>=16):
            nfl = next_fast_len(len(sig) + GUARD_SAMPLES - 1)
            key = ( nfl , tuple(int(i) for i in ix) )
            specter = self.fft.get(key)
            if specter is None:
                specter = rfft(templates[:, ::-1].copy(), n=nfl, axis=1)
                if( len(self.fft) >= 6 ):
                    self.fft.clear()
                self.fft[key] = specter
            corrnumerator = irfft(specter * rfft(sig, n = nfl)[np.newaxis,:], n=nfl, axis=1) [:, GUARD_SAMPLES -1 : GUARD_SAMPLES - 1 + positions]
        else:
            strides = (sig.strides[0], sig.strides[0])
            windows = np.lib.stride_tricks.as_strided(sig, shape=(positions, GUARD_SAMPLES), strides=strides, writeable=False)
            corrnumerator = (windows @ templates.T).T

        power = np.concatenate( ([0.0], np.cumsum(sig.astype(np.float64) ** 2 ) ) )
        energy = np.sqrt( np.maximum(0.0, power[GUARD_SAMPLES:] - power[:-GUARD_SAMPLES]) ).astype(np.float32)
        norms = self.detectorNorms[ix]
        denominator = energy[np.newaxis,:] * norms[:, np.newaxis]
        correlation = np.zeros_like(corrnumerator, dtype=np.float32)
        np.divide(corrnumerator, denominator, out=correlation, where=denominator > 1e-5)
        np.clip(correlation, -1.0, 1.0, out=correlation)
        return np.arange(low, low + positions), correlation


    def close(self):
        normalStart = self.buffer.end - (SEARCH_WINDOW_FRAMES * FRAME_SAMLES + DATA_SAMPLES + TRACK_RADIUS)
        discardBefore = normalStart
        if self.state == 'reacquire' and self.lastGuard is not None:
            recoveryKeep = GAP_RECOVERY_MAX_FRAMES * FRAME_SAMLES + GUARD_SAMPLES + GAP_RECOVERY_RADIUS
            capStart = self.buffer.end - recoveryKeep
            recoveryStart = self.lastGuard
            discardBefore = max(capStart, min(normalStart, recoveryStart))
        self.buffer.discardBefore(max(self.buffer.firstIndex, int(discardBefore)))

    def finish(self):
        if(self.half > 0):
            self.buffer.append(np.zeros(self.half, dtype=np.float32))
            if(self.endWall is not None):
                self.endWall += self.half / RATE
            self.endIndex = self.buffer.end
        while(self.state == 'locked'):
            if(not self.track(final=True)):
                break